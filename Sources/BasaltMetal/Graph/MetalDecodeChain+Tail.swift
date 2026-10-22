import BasaltCore
import Metal

/// The two steps that join one chained decode step to the next, and the table description the second of them needs.
extension MetalDecodeChain {
    /// One row of an embedding table, measured the way a gather kernel needs it.
    struct RowTable {
        let rowElements: Int
        let rowBytes: Int

        let groupsPerRow: Int
        let groupSize: Int

        private let hasPlanes: Bool
        private let name: String
        private let quantisation: QuantisationScheme

        init(
            of view: TensorView, refusing refuse: (String) -> EngineError
        ) throws(EngineError) {
            guard view.shape.rank >= 2, let rowCount = view.shape.dimensions.last, rowCount > 0
            else {
                throw refuse("an embedding table is a matrix and this is \(view.shape.dimensions)")
            }
            let elements = view.elementCount / rowCount
            let block = view.quantisation.blockElementCount
            guard block > 0, elements % block == 0 else {
                throw refuse(
                    "a row of \(view.descriptor.name) is \(elements) weights, which is not a "
                        + "whole number of \(block)-weight blocks")
            }
            self.rowElements = elements
            self.rowBytes = (elements / block) * view.quantisation.blockByteCount
            self.groupsPerRow = elements / block
            self.groupSize = block
            self.hasPlanes = view.scales != nil && view.biases != nil
            self.name = view.descriptor.name
            self.quantisation = view.quantisation
        }

        /// The kernel that decodes one row, and its unit count; `offset` matters because `bytesNoCopy` rounds the buffer down to a page while the tensor starts wherever the file put it.
        func kernel(
            atOffset offset: Int, refusing refuse: (String) -> EngineError
        ) throws(EngineError) -> (kernel: MetalKernel, unitCount: Int) {
            if let packing = MetalPacking.of(quantisation) {
                guard let gather = packing.gather else {
                    throw refuse("no Metal kernel gathers a row of \(quantisation)")
                }
                // Planes are optional only in the type, not the arithmetic: a gather bound a null buffer reads undefined memory and emits a fluent wrong row.
                guard !packing.hasSiblingPlanes || hasPlanes else {
                    throw refuse(
                        "\(quantisation) keeps its scale and bias in sibling planes and \(name) "
                            + "arrived with neither")
                }
                return (gather, rowElements / packing.weightsPerUnit)
            }
            switch quantisation {
                case .none(.float32):
                    guard offset % TensorDataType.float32.byteWidth == 0 else {
                        throw refuse(
                            "an fp32 embedding table \(offset) bytes into its page cannot be read "
                                + "by a typed load")
                    }
                    return (.gatherFloat32, rowElements)
                // No alignment test needed: `loadHalf` reads two bytes and assembles them, unlike the typed fp32 load above.
                case .none(.float16): return (.gatherFloat16, rowElements)
                default:
                    throw refuse("no Metal kernel gathers a row of \(quantisation)")
            }
        }
    }

    /// Everything the argmax and the gather need, resolved once.
    struct Tail {
        let logits: Int
        let residual: Int
        let table: MetalGraphStep.WrappedWeight
        let tokens: Int
        let forbidden: Int
        let kernel: MetalKernel
        let unitCount: Int
        let rowBytes: Int
        let scale: Float
        let vocabulary: Int

        /// The table's two sibling planes, each its own page-aligned buffer; `nil` when the scales are inside the block (every ggml packing).
        let planes: (scales: MetalGraphStep.WrappedWeight, biases: MetalGraphStep.WrappedWeight)?

        let groupsPerRow: Int
        let groupSize: Int

        /// Two dispatches, not one: argmax writes `tokens[index]` and the gather reads it, and a threadgroup cannot wait on another threadgroup.
        func steps(at index: Int) -> [MetalGraphStep] {
            var gatherBindings = [
                MetalGraphStep.Binding(.buffer(table.buffer), at: 0),
                MetalGraphStep.Binding(.buffer(residual), at: 1),
                MetalGraphStep.Binding(.buffer(tokens), at: 3)
            ]
            if let planes {
                gatherBindings.append(
                    MetalGraphStep.Binding(.buffer(planes.scales.buffer), at: 4))
                gatherBindings.append(
                    MetalGraphStep.Binding(.buffer(planes.biases.buffer), at: 5))
            }
            return [
                MetalGraphStep(
                    kernel: .fixed(.argmax),
                    bindings: [
                        MetalGraphStep.Binding(.buffer(logits), at: 0),
                        MetalGraphStep.Binding(.buffer(tokens), at: 1),
                        MetalGraphStep.Binding(.buffer(forbidden), at: 3)
                    ],
                    // `forbiddenCount` is 0 here and unused: every submission restates it, since suppression is a property of the generation, not this once-per-model build.
                    payload: .argmax(
                        ArgmaxParams(
                            count: UInt32(vocabulary), slot: UInt32(index), forbiddenCount: 0)),
                    payloadIndex: 2,
                    threadgroups: MTLSize(width: 1, height: 1, depth: 1),
                    writes: [.buffer(tokens)]),
                MetalGraphStep(
                    kernel: .fixed(kernel),
                    bindings: gatherBindings,
                    payload: .gather(
                        GatherParams(
                            unitCount: UInt32(unitCount), weightOffset: UInt32(table.offset),
                            rowStride: UInt32(rowBytes), slot: UInt32(index), scale: scale,
                            scaleOffset: UInt32(planes?.scales.offset ?? 0),
                            biasOffset: UInt32(planes?.biases.offset ?? 0),
                            groupsPerRow: UInt32(planes == nil ? 0 : groupsPerRow),
                            groupSize: UInt32(planes == nil ? 0 : groupSize))),
                    payloadIndex: 2,
                    threadgroups: MTLSize(
                        width: unitCount.dividedRoundingUp(
                            by: kernel.threadsPerThreadgroup),
                        height: 1, depth: 1),
                    writes: [.buffer(residual)])
            ]
        }
    }
}

extension MetalGraphStep {
    /// This step with its buffer slots remapped and its payload replaced.
    func substituting(_ map: [Int: Int], payload replacement: Payload) -> MetalGraphStep {
        func moved(_ source: Source) -> Source {
            guard case .buffer(let slot) = source, let instead = map[slot] else { return source }
            return .buffer(instead)
        }
        return MetalGraphStep(
            kernel: kernel,
            bindings: bindings.map { Binding(moved($0.source), at: $0.index) },
            payload: replacement, payloadIndex: payloadIndex, threadgroups: threadgroups,
            writes: writes.map(moved), scratch: scratch, layer: layer)
    }
}
