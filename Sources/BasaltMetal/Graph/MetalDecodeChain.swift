import BasaltCore
import Foundation
import Metal

/// N decode steps encoded into one command buffer, joined on the device.
///
/// **What this removes, and why nothing cheaper removes it.** A token's wall
/// time is host encode, plus device execution, plus the round trip that joins
/// them. On this machine the third is ~460 µs — commit to GPU start, GPU end to
/// this thread waking — and it is paid once per *submission*, not once per
/// dispatch, so encoding differently does not touch it. The host is in the loop
/// only because two pieces of arithmetic live there: the argmax over the logits
/// and the gather of the next embedding row. `Sampling.metal` moves both onto
/// the device, and this type is what wires them up: step *k*'s argmax writes an
/// identifier into a device buffer, step *k*'s gather reads that buffer and
/// writes the residual stream step *k+1* begins from, and the host sees none of
/// it until the whole batch lands.
///
/// **Three things differ between one chained step and the next, and each is
/// handled where it is cheapest.**
///
/// - *The ring position.* An append's slot and a reduction's visible length are
///   already per-token constants; there are simply N sets of them now, patched
///   before the commit, exactly as one set was before.
/// - *The rotation tables.* The host cannot write into a command buffer it has
///   already committed, so all N sets are staged end to end and each step is
///   told where its own begins — ``RopeParams/tableOffset``. A constant rather
///   than an encoder offset because a constant is already re-stated per step and
///   a binding is not.
/// - *Nothing else.* Every other binding, pipeline and threadgroup count is
///   identical across the N repeats, which is why the encoding is planned once
///   over the whole concatenated list and the elision that makes a step cheap to
///   encode survives the step boundary.
///
/// ### Concurrency
/// `@unchecked Sendable` for the reason ``MetalBufferBox`` gives: the `MTLBuffer`
/// and `MTLComputePipelineState` references here are written once when the chain
/// is prepared and only read afterwards, and the buffers' contents are written
/// under ``MetalCompiledGraph``'s submission lock.
struct MetalDecodeChain: @unchecked Sendable {
    /// The most steps one submission may chain. A chain may be *run* for fewer,
    /// because the encoding is a prefix and a prefix's elision is sound.
    let steps: Int

    /// Entries of ``encodings`` one chained step occupies: the region's own
    /// steps, plus the argmax and the gather that join it to the next.
    let stride: Int

    let encodings: [MetalStepEncoding]

    /// Runs with no dependency inside them, over ``encodings`` indices. One
    /// `memoryBarrier` separates each from the next, including across a step
    /// boundary — the gather writes the residual stream the next step's first
    /// block reads.
    let groups: [Range<Int>]

    /// Every chained step's constants, laid end to end in one buffer.
    let constants: MetalBufferBox

    /// The slots each chained step rewrites per token, indexed by step.
    let dynamicPayloads: [[MetalCompiledGraph.DynamicPayload]]

    /// Where each step's ``ArgmaxParams`` lives, so a submission can restate how
    /// many identifiers this *generation* forbids. Fixed at build time would be
    /// wrong: one region serves many streams and each may suppress something
    /// different.
    let argmaxPayloads: [Int]

    /// The vocabulary the argmax reduces over, restated with the count above.
    let vocabulary: Int

    /// Where the identifiers land: `steps` `UInt32`s, written by the argmax and
    /// read by the gather without the host between them.
    let tokens: MetalBufferBox

    /// The suppressed identifiers, rewritten per submission.
    let forbidden: (buffer: any MTLBuffer, capacity: Int)

    /// The residual stream entering the first block — staged by the host for
    /// step zero and written by the gather for every step after it.
    let residual: (name: String, buffer: any MTLBuffer, byteCount: Int)

    /// Every other per-step input, at `steps` times its single-step width.
    let staged: [(name: String, buffer: any MTLBuffer, byteCount: Int)]

    /// Held so a wrapped table's pages stay mapped and wired for the chain's
    /// life, exactly as ``MetalGraphProgram/buffers`` holds the region's.
    let held: [MetalBufferBox]
}

extension MetalDecodeChain {
    /// Prepares `program` to run `steps` decode steps per submission.
    ///
    /// - Throws: ``EngineError/unsupportedOperation(backend:operation:)`` naming
    ///   what about this region or this checkpoint cannot be chained, or
    ///   ``EngineError/allocationTooLarge(requested:limit:)`` for a staging
    ///   buffer the device refused.
    /// - Complexity: O(`steps` · *region steps*), once per model.
    /// Identifiers one submission may suppress. Three is what a checkpoint's
    /// terminator list actually holds; sixteen is room for a caller that wants
    /// more, and the argmax pays one comparison per entry per element it reads.
    static let forbiddenCapacity = 16

    static func build(
        program: MetalGraphProgram, context: MetalContext, steps: Int, residualInput: String,
        embedding: TensorView, embeddingScale: Float
    ) throws(EngineError) -> MetalDecodeChain {
        func refuse(_ what: String) -> EngineError {
            .unsupportedOperation(
                backend: MetalBackend.backendIdentifier.rawValue, operation: what)
        }
        guard steps >= 2 else {
            throw refuse("a chain of \(steps) step(s) is the unchained path, which already exists")
        }
        guard program.outputs.count == 1 else {
            throw refuse(
                "a chained region reads back one value and this one declares "
                    + "\(program.outputs.count)")
        }
        guard let residual = program.inputs.first(where: { $0.name == residualInput }) else {
            throw refuse("this region has no input named \(residualInput) for the gather to write")
        }
        // One position per step, because a chained step's whole premise is that
        // the *one* token it chose is the *one* token the next step embeds. A
        // region compiled for a prompt chunk appends several positions per block
        // and has no such token; it is refused here rather than silently given a
        // ring plan that advances by the wrong stride.
        guard program.attentionLayers.allSatisfy({ $0.tokenCount == 1 }) else {
            throw refuse(
                "this region runs \(program.attentionLayers.first?.tokenCount ?? 0) positions per "
                    + "step, and a chain joins one token to the next")
        }
        let table = try RowTable(of: embedding, refusing: refuse)
        guard table.rowElements * TensorDataType.float32.byteWidth == residual.byteCount else {
            throw refuse(
                "the embedding table's rows are \(table.rowElements) wide and \(residualInput) "
                    + "holds \(residual.byteCount / 4)")
        }

        // The N-wide twins of every input the host stages per step, and the
        // three buffers the two chaining kernels need. Appended to the region's
        // own array so that one `MetalStepEncoding.plan` resolves both.
        var buffers = program.buffers
        var substitution: [Int: Int] = [:]
        var staged: [(name: String, buffer: any MTLBuffer, byteCount: Int)] = []
        for input in program.inputs where input.name != residualInput {
            let bytes = input.byteCount * steps
            guard let wide = context.emptyBuffer(byteCount: bytes) else {
                throw EngineError.allocationTooLarge(
                    requested: bytes, limit: context.allocationBytes)
            }
            substitution[input.buffer] = buffers.count
            buffers.append(MetalBufferBox(wide))
            staged.append((input.name, wide, input.byteCount))
        }
        let identifiers = MemoryLayout<UInt32>.stride * steps
        // Allocated whatever a run forbids, and never left unbound: an argument
        // a kernel declares and a dispatch does not bind fails Metal's
        // validation layer even though no result changes, and validation is the
        // only automatic check that a kernel and its dispatch still agree. See
        // ``MetalKernel/gemvPlaceholderBufferIndices``.
        let bannedBytes = MemoryLayout<UInt32>.stride * Self.forbiddenCapacity
        guard let tokens = context.emptyBuffer(byteCount: identifiers),
            let forbiddenBuffer = context.emptyBuffer(byteCount: bannedBytes)
        else {
            throw EngineError.allocationTooLarge(
                requested: identifiers + bannedBytes, limit: context.allocationBytes)
        }
        var held: [MetalBufferBox] = []
        /// Maps `plane` to a device buffer and a slot, holding it alive.
        ///
        /// Shared by the weights and the two sibling planes because they are
        /// three tensors of one table and each starts at its own arbitrary
        /// offset inside its own page: one of them can be aligned and another
        /// not, so there is no single offset to share.
        func wrap(_ plane: Data) -> MetalGraphStep.WrappedWeight? {
            var slot: MetalGraphStep.WrappedWeight?
            let ok: Void? = context.withDeviceBuffer(plane) { buffer, offset in
                held.append(MetalBufferBox(buffer, backing: embedding))
                slot = MetalGraphStep.WrappedWeight(buffer: buffers.count, offset: offset)
                buffers.append(MetalBufferBox(buffer, backing: embedding))
            }
            return ok == nil ? nil : slot
        }
        guard let wrapped = wrap(embedding.bytes) else {
            throw refuse("could not wrap \(embedding.descriptor.name) as an MTLBuffer")
        }
        let gatherKernel = try table.kernel(atOffset: wrapped.offset, refusing: refuse)
        // The two planes, for a packing that keeps its scale and bias out of the
        // block. `kernel` above has already refused a table that needs them and
        // has neither, so a `nil` here is a wrap that failed and not a table
        // without planes.
        var planes: (scales: MetalGraphStep.WrappedWeight, biases: MetalGraphStep.WrappedWeight)?
        if MetalPacking.of(embedding.quantisation)?.hasSiblingPlanes == true {
            guard let scaleBytes = embedding.scales, let biasBytes = embedding.biases,
                let scalePlane = wrap(scaleBytes), let biasPlane = wrap(biasBytes)
            else {
                throw refuse(
                    "could not wrap \(embedding.descriptor.name)'s scale and bias planes as "
                        + "MTLBuffers")
            }
            planes = (scalePlane, biasPlane)
        }
        let tokensSlot = buffers.count
        buffers.append(MetalBufferBox(tokens))
        let forbiddenSlot = buffers.count
        buffers.append(MetalBufferBox(forbiddenBuffer))
        held.append(MetalBufferBox(tokens))
        held.append(MetalBufferBox(forbiddenBuffer))

        let logits = program.outputs[0]
        let vocabulary = logits.byteCount / TensorDataType.float32.byteWidth
        let tail = Tail(
            logits: logits.buffer, residual: residual.buffer, table: wrapped, tokens: tokensSlot,
            forbidden: forbiddenSlot, kernel: gatherKernel.kernel,
            unitCount: gatherKernel.unitCount, rowBytes: table.rowBytes, scale: embeddingScale,
            vocabulary: vocabulary, planes: planes, groupsPerRow: table.groupsPerRow,
            groupSize: table.groupSize)

        var chained: [MetalGraphStep] = []
        var payloads = MetalConstantTable()
        var dynamic = [[MetalCompiledGraph.DynamicPayload]](repeating: [], count: steps)
        var argmaxPayloads: [Int] = []
        chained.reserveCapacity(steps * (program.steps.count + 2))
        for step in 0..<steps {
            for original in program.steps {
                let moved = original.substituting(
                    substitution, payload: Self.turning(original, at: step))
                chained.append(moved)
                switch moved.payload {
                case .append, .attention:
                    // Never interned. Two chained steps say the same thing here
                    // until they are patched, and sharing a slot would give them
                    // one ring position between them — which is a cache whose
                    // every step lands on top of the last.
                    let offset = payloads.appendUnique(moved.payload)
                    guard let layer = moved.layer else { continue }
                    dynamic[step].append(
                        MetalCompiledGraph.DynamicPayload(
                            offset: offset, payload: moved.payload, layer: layer))
                default: payloads.append(moved.payload)
                }
            }
            for chaining in tail.steps(at: step) {
                chained.append(chaining)
                // The argmax's is rewritten per submission, so it gets a slot of
                // its own rather than sharing one with an identical twin.
                if case .argmax = chaining.payload {
                    argmaxPayloads.append(payloads.appendUnique(chaining.payload))
                } else {
                    payloads.append(chaining.payload)
                }
            }
        }
        guard let constants = context.copiedBuffer(Data(payloads.bytes)) else {
            throw refuse("could not upload \(payloads.bytes.count) bytes of chained constants")
        }

        let stride = program.steps.count + 2
        var groups: [Range<Int>] = []
        groups.reserveCapacity(steps * (program.groups.count + 2))
        for step in 0..<steps {
            let base = step * stride
            for group in program.groups {
                groups.append((base + group.lowerBound)..<(base + group.upperBound))
            }
            // The two chaining kernels each depend on what the one before wrote,
            // so neither joins a run.
            groups.append((base + program.steps.count)..<(base + program.steps.count + 1))
            groups.append((base + program.steps.count + 1)..<(base + stride))
        }

        return MetalDecodeChain(
            steps: steps, stride: stride,
            encodings: MetalStepEncoding.plan(
                chained, context: context, buffers: buffers, constants: payloads.offsets),
            groups: groups, constants: MetalBufferBox(constants), dynamicPayloads: dynamic,
            argmaxPayloads: argmaxPayloads, vocabulary: vocabulary,
            tokens: MetalBufferBox(tokens),
            forbidden: (forbiddenBuffer, Self.forbiddenCapacity),
            residual: (
                residualInput, program.buffers[residual.buffer].buffer, residual.byteCount
            ),
            staged: staged, held: held)
    }

    /// `step` with its rotation told where its own tables begin.
    ///
    /// Derived from the payload rather than carried alongside it, because the
    /// element count of a rotation's tables is exactly what its own parameters
    /// already state — and the query and key rotations have different widths, so
    /// one shared offset would turn the keys of every block by the wrong angle.
    ///
    /// - Complexity: O(1).
    private static func turning(_ step: MetalGraphStep, at index: Int) -> MetalGraphStep.Payload {
        switch step.payload {
        case .rope(var parameters):
            parameters.tableOffset =
                UInt32(index) * parameters.headCount * parameters.headDimension
                * parameters.tokenCount
            return .rope(parameters)
        // A cache append that absorbed its key rotation turns the same tables
        // and needs the same offset. It is a separate case rather than a shared
        // one because the two payloads carry the head count under the same name
        // and different meanings — an append's is the *key/value* head count,
        // which is exactly the width its own rotation covered.
        case .append(var parameters) where parameters.hasRope != 0:
            parameters.tableOffset =
                UInt32(index) * parameters.headCount * parameters.headDimension
                * parameters.tokenCount
            return .append(parameters)
        default:
            return step.payload
        }
    }
}
