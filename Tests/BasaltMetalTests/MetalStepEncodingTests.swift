import BasaltBackends
import BasaltCore
import Testing

@testable import BasaltMetal

/// What a compiled region actually says to the encoder, against what it would
/// say if it repeated itself.
///
/// **The invariant is not "fewer calls"; it is that the state machine ends up in
/// the same place.** A compute encoder keeps a pipeline selected and a buffer
/// bound until something replaces it, so a step may skip a call *only* when the
/// state it wants is already the state it would set. Getting that wrong does not
/// throw — it runs a kernel against the buffer another kernel left behind, which
/// produces fluent output. So the check here replays the reduced encoding and
/// asserts it reaches the same bindings and the same pipeline at every step as
/// the full one would.
///
/// **The replay models `setBytes` as a binding, and that is the whole reason it
/// is written out rather than asserted at a summary level.** A constant does not
/// go to a table of its own: it puts a scratch allocation in the buffer table at
/// the index it is given. The first version of ``MetalStepEncoding`` did not
/// model that, and the indices genuinely collide — a projection's constant goes
/// to index 3 and the attention reduction's partials buffer is bound at index 3
/// — so from the second block onwards a reduction read whatever the projection
/// before it had left behind. Every full-model output stayed byte-identical to
/// llama.cpp; it was the fixtures with an awkward geometry that caught it.
@Suite("Incremental encoding")
struct MetalStepEncodingTests {
    /// A decode step and a prompt chunk, because they lower to different
    /// kernels at different indices and only one of the two collides.
    private static let widths = [1, 24]

    /// The compiled region of a whole step for a llama-shaped model at
    /// `tokenCount`.
    ///
    /// The region rather than its program, because the replay has to say which
    /// pipeline *object* a step wanted and only the region knows the table.
    private func region(layers: Int, tokenCount: Int = 1) async throws -> MetalCompiledGraph? {
        guard let backend = MetalFixtures.backend() else { return nil }
        var fixture = GraphFixtures(
            width: 32, heads: 4, keyValueHeads: 2, headDimension: 8, feedForward: 12,
            layers: layers)
        fixture.fill()
        let weights = try fixture.build()
        let support = try ArchitectureSupport(of: weights)
        let graph = try DecodeGraph.lower(
            of: weights, support: support, layerCount: layers,
            outputNorm: "output_norm.weight",
            head: tokenCount == 1 ? "output.weight" : nil, tokenCount: tokenCount)
        return try await backend.compile(graph) as? MetalCompiledGraph
    }

    /// What ends up in one slot of the encoder's buffer table.
    ///
    /// Object identity rather than the ``MetalGraphStep/Source`` that named it,
    /// because identity is what the kernel actually reads: two sources that
    /// resolve to the same `MTLBuffer` are the same binding however they were
    /// spelled, and an encoding that resolved one of them wrongly would compare
    /// equal on the symbol and differ on the buffer.
    private enum Bound: Hashable {
        case buffer(ObjectIdentifier)
        case keys
        case values
        case convolution
        case delta
        case savedConvolution
        case savedDelta
        /// The constant table, at this byte offset.
        ///
        /// **The offset is part of the identity and that is the whole point of
        /// carrying it.** A constant is now a real binding into a shared buffer,
        /// so a step that leaves the table bound at index 3 and a step that
        /// wants a different slot of it are *not* in the same state — and a
        /// reduction that compared only the buffer would skip the
        /// `setBufferOffset` and run a projection against another projection's
        /// shape. That is the same collision `setBytes` had at index 3, in the
        /// form the new scheme takes it.
        case constant(Int)
        case unresolved
    }

    /// What the full, unreduced step would leave at its index.
    private func bound(
        _ source: MetalGraphStep.Source, in program: MetalGraphProgram
    ) -> Bound {
        switch source {
            case .buffer(let slot):
                slot < program.buffers.count
                    ? .buffer(ObjectIdentifier(program.buffers[slot].buffer)) : .unresolved
            case .cacheKeys: .keys
            case .cacheValues: .values
            case .recurrentConvolution: .convolution
            case .recurrentDelta: .delta
            case .checkpointConvolution: .savedConvolution
            case .checkpointDelta: .savedDelta
        }
    }

    /// What the reduced encoding actually binds.
    private func bound(_ binding: MetalStepEncoding.Binding) -> Bound {
        switch binding.plane {
            case .keys: .keys
            case .values: .values
            case .convolution: .convolution
            case .delta: .delta
            case .savedConvolution: .savedConvolution
            case .savedDelta: .savedDelta
            case .none: binding.buffer.map { .buffer(ObjectIdentifier($0)) } ?? .unresolved
        }
    }

    /// The pipeline a step asks for, said without going through the resolution
    /// the reduction is built on.
    ///
    /// Stated independently on purpose: what this suite checks is that a step
    /// which *skips* its `setComputePipelineState` finds the one it wanted
    /// already selected, and reading both sides out of the same helper would
    /// make that a tautology. The flash kernel is the only one whose pipeline is
    /// not the library's — it is specialised on the head dimension, so the head
    /// is what names it.
    ///
    /// - Complexity: O(1).
    private func wanted(
        _ kernel: MetalGraphStep.Kernel, in region: MetalCompiledGraph
    ) -> ObjectIdentifier {
        if case .attentionFlash(let headDimension) = kernel,
            let specialised = region.context.flashPipelines.pair(headDimension: headDimension)
        {
            return ObjectIdentifier(specialised.float16)
        }
        if case .attentionSplit(let headDimension) = kernel,
            let specialised = region.context.flashPipelines.splitPair(
                headDimension: headDimension)
        {
            return ObjectIdentifier(specialised.float16)
        }
        // Decode attention is specialised on its head dimension too, in each of its three spellings.
        let pipelines = region.context.flashPipelines
        let decode: MetalStepEncoding.Pipeline? =
            switch kernel {
                case .attentionFlashDecode(let headDimension):
                    pipelines.flashDecodePair(headDimension: headDimension)
                case .attentionFusedDecode(let headDimension):
                    pipelines.fusedDecodePair(headDimension: headDimension)
                case .attentionFusedDecodeSplit(let headDimension):
                    pipelines.fusedDecodeSplitPair(headDimension: headDimension)
                default: nil
            }
        if let decode { return ObjectIdentifier(decode.float16) }
        return ObjectIdentifier(
            region.context.pipeline(MetalStepEncoding.variants(of: kernel).float16))
    }

    @Test(arguments: widths)
    func `replaying the reduced encoding reaches the state the full one would`(
        tokenCount: Int
    ) async throws {
        guard let compiled = try await region(layers: 4, tokenCount: tokenCount) else { return }
        let program = compiled.program
        // Where each step's constant belongs, rebuilt here rather than read off
        // the encodings, so the reduction is checked against a table and not
        // against itself.
        var table = MetalConstantTable()
        for step in program.steps { table.append(step.payload) }
        func slot(_ step: Int, _ which: Int) -> Bound {
            .constant(table.offsets[step] + which * MetalConstantTable.stride)
        }

        var reduced: [Int: Bound] = [:]
        var full: [Int: Bound] = [:]
        var selected: ObjectIdentifier?
        var scratch: Int?
        for (index, step) in program.steps.enumerated() {
            let encoding = program.encodings[index]
            for binding in encoding.bindings { reduced[binding.index] = bound(binding) }
            for constant in encoding.constants {
                reduced[constant.index] = .constant(constant.offset)
            }
            for binding in step.bindings { full[binding.index] = bound(binding.source, in: program) }
            for (which, at) in step.constantIndices.enumerated() { full[at] = slot(index, which) }
            if let pipeline = encoding.pipeline {
                selected = ObjectIdentifier(pipeline.of(.float16))
            }
            if let length = encoding.scratch { scratch = length.float16 }
            // Every buffer this step reads must be bound to what it named, its
            // constant must be the slot it belongs to, and the pipeline in force
            // must be the one it asked for.
            for binding in step.bindings {
                #expect(
                    reduced[binding.index] == bound(binding.source, in: program),
                    "step \(index) reads a stale binding at index \(binding.index)")
            }
            for (which, at) in step.constantIndices.enumerated() {
                #expect(
                    reduced[at] == slot(index, which),
                    "step \(index) reads a stale constant at index \(at)")
            }
            #expect(
                selected == wanted(step.kernel, in: compiled),
                "step \(index) runs under another kernel")
            if step.scratch != .none {
                #expect(
                    scratch
                        == MetalStepEncoding.scratchLength(
                            of: step.scratch, elementBytes: TensorDataType.float16.byteWidth),
                    "step \(index) runs on another scratch length")
            }
            #expect(reduced == full, "step \(index) leaves the encoder in another state")
        }
    }

    @Test(arguments: widths)
    func `two steps sharing a constant index do not share its slot`(
        tokenCount: Int
    ) async throws {
        // **The collision this forecloses has happened.** A GEMV's constant goes
        // to argument index 3 and the attention reduction's partials buffer is
        // bound at index 3, and both run once a block. When the constant was
        // `setBytes` the hazard was that the reduction inherited a projection's
        // bytes; now that it is an offset into a shared table the hazard is the
        // same shape — a step skipping its `setBufferOffset` because the *buffer*
        // at its index is already right. So: every index that ever carries a
        // constant must be handed a fresh offset whenever the step before it put
        // something else there, and no two steps whose payloads differ may be
        // given the same slot.
        guard let compiled = try await region(layers: 4, tokenCount: tokenCount) else { return }
        let program = compiled.program
        var table = MetalConstantTable()
        for step in program.steps { table.append(step.payload) }
        var byOffset: [Int: [UInt8]] = [:]
        for (index, step) in program.steps.enumerated() {
            let bytes = MetalConstantTable.encode(step.payload)
            if let existing = byOffset[table.offsets[index]] {
                #expect(existing == bytes, "step \(index) shares a slot with another payload")
            }
            byOffset[table.offsets[index]] = bytes
        }
        // And a constant index that a buffer binding also uses is genuinely
        // shared, so the reduction above is doing work rather than passing
        // vacuously.
        let constantIndices = Set(program.steps.flatMap(\.constantIndices))
        let bufferIndices = Set(program.steps.flatMap { $0.bindings.map(\.index) })
        #expect(
            !constantIndices.isDisjoint(with: bufferIndices),
            "no index carries both a constant and a buffer; the replay proves nothing")
    }

    @Test(arguments: widths)
    func `a region repeats itself, and the repetition is what is removed`(
        tokenCount: Int
    ) async throws {
        guard let compiled = try await region(layers: 4, tokenCount: tokenCount) else { return }
        let program = compiled.program
        let stated = program.steps.reduce(0) { $0 + $1.bindings.count }
        let issued = program.encodings.reduce(0) { $0 + $1.bindings.count }
        let pipelines = program.encodings.filter { $0.pipeline != nil }.count
        // Worth doing at all: a region that never repeated itself would gain
        // nothing here, and this one does. Measured on the 30-block model this
        // engine is benchmarked against, the reduction is 1657 bindings to 1447
        // and 452 pipeline selections to 332.
        #expect(issued < stated)
        #expect(pipelines < program.steps.count)
        // And the first step can skip nothing, because nothing precedes it.
        #expect(program.encodings.first?.bindings.count == program.steps.first?.bindings.count)
        #expect(program.encodings.first?.pipeline != nil)
    }
}
