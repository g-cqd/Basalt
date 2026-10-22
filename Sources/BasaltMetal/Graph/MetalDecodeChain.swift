import BasaltCore
import Foundation
import Metal

/// N decode steps encoded into one command buffer, joined on the device.
/// @unchecked Sendable: buffer/pipeline references are written once when the chain is prepared and only read after, and buffer contents are written under `MetalCompiledGraph`'s submission lock.
struct MetalDecodeChain: @unchecked Sendable {
    /// Max steps a submission may chain; running fewer is sound because the encoding is a prefix.
    let steps: Int

    /// Entries of `encodings` per chained step: the region's own steps, plus the argmax and gather that join it to the next.
    let stride: Int

    let encodings: [MetalStepEncoding]

    /// Barrier-separated run ranges over `encodings`; a boundary also falls across each step join, since the gather writes the residual the next step's first block reads.
    let groups: [Range<Int>]

    let constants: MetalBufferBox

    let dynamicPayloads: [[MetalCompiledGraph.DynamicPayload]]

    /// Where each step's ArgmaxParams lives; kept dynamic per submission because different streams forbid different identifiers.
    let argmaxPayloads: [Int]

    let vocabulary: Int

    let tokens: MetalBufferBox

    let forbidden: (buffer: any MTLBuffer, capacity: Int)

    /// Residual entering the first block: host-staged for step zero, gather-written for every step after.
    let residual: (name: String, buffer: any MTLBuffer, byteCount: Int)

    let staged: [(name: String, buffer: any MTLBuffer, byteCount: Int)]

    /// Keeps a wrapped table's pages mapped for the chain's life — without this they could unmap while the GPU still reads them.
    let held: [MetalBufferBox]
}

extension MetalDecodeChain {
    /// Checkpoints hold up to 3 terminators; 16 leaves headroom for callers wanting more.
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
        // Refused rather than silently given a ring plan that advances by the wrong stride: a chain assumes one token per step, which a prompt-chunk region does not have.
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
        // Always allocated and bound even when a run forbids nothing: an unbound declared buffer fails Metal's validation layer.
        let bannedBytes = MemoryLayout<UInt32>.stride * Self.forbiddenCapacity
        guard let tokens = context.emptyBuffer(byteCount: identifiers),
            let forbiddenBuffer = context.emptyBuffer(byteCount: bannedBytes)
        else {
            throw EngineError.allocationTooLarge(
                requested: identifiers + bannedBytes, limit: context.allocationBytes)
        }
        var held: [MetalBufferBox] = []
        /// Maps `plane` to a device buffer and slot, holding it alive; called separately per plane because each starts at its own offset within its own page, and pages need not share alignment.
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
        // nil here means the wrap failed, not that this table lacks planes — `kernel` above already refused tables that need planes but have none.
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
        for step in 0 ..< steps {
            for original in program.steps {
                let moved = original.substituting(
                    substitution, payload: Self.turning(original, at: step))
                chained.append(moved)
                switch moved.payload {
                    case .append, .attention:
                        // Not interned: sharing a slot across steps before they are patched would give every step the same ring position, each overwriting the last.
                        let offset = payloads.appendUnique(moved.payload)
                        guard let layer = moved.layer else { continue }
                        dynamic[step]
                            .append(
                                MetalCompiledGraph.DynamicPayload(
                                    offset: offset, payload: moved.payload, layer: layer))
                    default: payloads.append(moved.payload)
                }
            }
            for chaining in tail.steps(at: step) {
                chained.append(chaining)
                // Rewritten per submission, so it needs its own slot rather than sharing an identical twin's.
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
        for step in 0 ..< steps {
            let base = step * stride
            for group in program.groups {
                groups.append((base + group.lowerBound) ..< (base + group.upperBound))
            }
            // Each chaining kernel depends on what the previous one wrote, so neither can join a barrier-free run.
            groups.append((base + program.steps.count) ..< (base + program.steps.count + 1))
            groups.append((base + program.steps.count + 1) ..< (base + stride))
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

    /// `step` with its rotation told where its own tables begin; query and key rotations have different widths, so a shared offset would rotate the keys by the wrong angle.
    private static func turning(_ step: MetalGraphStep, at index: Int) -> MetalGraphStep.Payload {
        switch step.payload {
            case .rope(var parameters):
                parameters.tableOffset =
                    UInt32(index) * parameters.headCount * parameters.headDimension
                    * parameters.tokenCount
                return .rope(parameters)
            // Separate case, not merged with `.rope`: both payloads name a `headCount` field, but append's means the key/value head count, not the same thing `.rope`'s does.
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
