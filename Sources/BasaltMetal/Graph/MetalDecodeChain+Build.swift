import BasaltCore
import Foundation
import Metal

extension MetalDecodeChain {
    /// Checkpoints hold up to 3 terminators; 16 leaves headroom for callers wanting more.
    static let forbiddenCapacity = 16

    static func build(
        program: MetalGraphProgram, context: MetalContext, steps: Int, residualInput: String,
        embedding: TensorView, embeddingScale: Float
    ) throws(EngineError) -> MetalDecodeChain {
        let (residual, table) = try check(
            program, steps: steps, residualInput: residualInput, embedding: embedding)
        var store = ChainBuffers(buffers: program.buffers)
        let staged = try store.stage(
            program.inputs.filter { $0.name != residualInput }, steps: steps, context: context)
        let identifiers = MemoryLayout<UInt32>.stride * steps
        // Always allocated and bound even when a run forbids nothing: an unbound declared buffer fails Metal's validation layer.
        let bannedBytes = MemoryLayout<UInt32>.stride * Self.forbiddenCapacity
        guard let tokens = context.emptyBuffer(byteCount: identifiers),
            let forbiddenBuffer = context.emptyBuffer(byteCount: bannedBytes)
        else {
            throw EngineError.allocationTooLarge(
                requested: identifiers + bannedBytes, limit: context.allocationBytes)
        }
        let logits = program.outputs[0]
        let vocabulary = logits.byteCount / TensorDataType.float32.byteWidth
        let tail = try store.tail(
            Tail.Ends(logits: logits.buffer, residual: residual.buffer, vocabulary: vocabulary),
            embedding: embedding, table: table, scale: embeddingScale,
            buffers: (tokens: tokens, forbidden: forbiddenBuffer), context: context)

        let unrolled = unroll(program, steps: steps, substitution: store.substitution, tail: tail)
        guard let constants = context.copiedBuffer(Data(unrolled.payloads.bytes)) else {
            throw refuse("could not upload \(unrolled.payloads.bytes.count) bytes of chained constants")
        }
        let stride = program.steps.count + 2
        return MetalDecodeChain(
            steps: steps, stride: stride,
            encodings: MetalStepEncoding.plan(
                unrolled.steps, context: context, buffers: store.buffers,
                constants: unrolled.payloads.offsets),
            groups: groups(of: program, steps: steps, stride: stride),
            constants: MetalBufferBox(constants), dynamicPayloads: unrolled.dynamic,
            argmaxPayloads: unrolled.argmaxPayloads, vocabulary: vocabulary,
            tokens: MetalBufferBox(tokens),
            forbidden: (forbiddenBuffer, Self.forbiddenCapacity),
            residual: (
                residualInput, program.buffers[residual.buffer].buffer, residual.byteCount
            ),
            staged: staged, held: store.held)
    }

    static func refuse(_ what: String) -> EngineError {
        .unsupportedOperation(backend: MetalBackend.backendIdentifier.rawValue, operation: what)
    }

    /// The region's shape, refused here when a chain cannot join it to itself.
    private static func check(
        _ program: MetalGraphProgram, steps: Int, residualInput: String, embedding: TensorView
    ) throws(EngineError) -> (residual: (name: String, buffer: Int, byteCount: Int), table: RowTable) {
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
        guard program.attentionLayers.allSatisfy({ $0.tokenCount == 1 }),
            (program.cacheRequirement?.recurrent?.tokenCount ?? 1) == 1
        else {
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
        return (residual, table)
    }

    /// Every step's region and its two chaining kernels, with each payload placed in the constant table.
    private static func unroll(
        _ program: MetalGraphProgram, steps: Int, substitution: [Int: Int], tail: Tail
    ) -> Unrolled {
        var unrolled = Unrolled(steps: steps)
        unrolled.steps.reserveCapacity(steps * (program.steps.count + 2))
        for step in 0 ..< steps {
            for original in program.steps {
                let moved = original.substituting(
                    substitution, payload: Self.turning(original, at: step))
                unrolled.steps.append(moved)
                switch moved.payload {
                    case .append, .attention, .fusedDecodeAttention:
                        // Not interned: sharing a slot across steps before they are patched would give every step the same ring position, each overwriting the last.
                        let offset = unrolled.payloads.appendUnique(moved.payload)
                        guard let layer = moved.layer else { continue }
                        unrolled.dynamic[step]
                            .append(
                                MetalCompiledGraph.DynamicPayload(
                                    offset: offset, payload: moved.payload, layer: layer))
                    default: unrolled.payloads.append(moved.payload)
                }
            }
            for chaining in tail.steps(at: step) {
                unrolled.steps.append(chaining)
                // Rewritten per submission, so it needs its own slot rather than sharing an identical twin's.
                if case .argmax = chaining.payload {
                    unrolled.argmaxPayloads.append(unrolled.payloads.appendUnique(chaining.payload))
                } else {
                    unrolled.payloads.append(chaining.payload)
                }
            }
        }
        return unrolled
    }

    private static func groups(of program: MetalGraphProgram, steps: Int, stride: Int) -> [Range<Int>] {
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
        return groups
    }

    /// The unrolled chain before its constants are uploaded.
    private struct Unrolled {
        var steps: [MetalGraphStep] = []
        var payloads = MetalConstantTable()
        var dynamic: [[MetalCompiledGraph.DynamicPayload]]
        var argmaxPayloads: [Int] = []

        init(steps count: Int) {
            dynamic = [[MetalCompiledGraph.DynamicPayload]](repeating: [], count: count)
        }
    }
}
