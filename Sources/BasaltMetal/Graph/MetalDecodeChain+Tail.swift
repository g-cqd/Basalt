import BasaltCore
import Metal

/// The two steps that join one chained decode step to the next, and the table
/// description the second of them needs.
///
/// Kept apart from the chain's own construction because they are the only part
/// of it that is about *this checkpoint* rather than about this region: which
/// decoder reads its embedding table, how wide a row is, and what a row is
/// scaled by.
extension MetalDecodeChain {
    /// One row of an embedding table, measured the way a gather kernel needs it.
    ///
    /// The arithmetic is ``TensorView/rows(_:)``'s, restated here rather than
    /// reached through it because a gather names its row on the *device* — the
    /// host never learns which one, so it can never slice.
    struct RowTable {
        let rowElements: Int
        let rowBytes: Int

        /// Quantisation groups one row spans, and the weights in each. Together
        /// they are what lets a gather index a sibling plane: the planes are
        /// row-major over the same rows, so row `r`'s groups begin at
        /// `r * groupsPerRow`. Meaningless for a packing whose scales are in the
        /// block, and unread there.
        let groupsPerRow: Int
        let groupSize: Int

        /// Whether the view arrived with both planes. Recorded at construction
        /// because that is where the view is, and read by ``kernel(atOffset:refusing:)``
        /// where the refusal belongs.
        private let hasPlanes: Bool
        private let name: String
        private let quantisation: QuantisationScheme

        /// - Throws: whatever `refusing` builds, for a table that is not a
        ///   matrix or whose rows are not a whole number of blocks.
        /// - Complexity: O(1).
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

        /// The kernel that decodes one row of this table, and how many units of
        /// work it takes.
        ///
        /// - Parameter offset: where the table starts inside its page-aligned
        ///   buffer, which is the one thing a dense gather cannot work around: it
        ///   loads a `float` at a computed address, and `bytesNoCopy` rounds down
        ///   to a page while a tensor starts wherever the file put it.
        /// - Throws: whatever `refusing` builds, for a packing with no gather or
        ///   a table that arrived without the planes its packing needs.
        /// - Complexity: O(1).
        func kernel(
            atOffset offset: Int, refusing refuse: (String) -> EngineError
        ) throws(EngineError) -> (kernel: MetalKernel, unitCount: Int) {
            if let packing = MetalPacking.of(quantisation) {
                guard let gather = packing.gather else {
                    throw refuse("no Metal kernel gathers a row of \(quantisation)")
                }
                // The planes are not optional in the arithmetic, only in the
                // type. A gather bound a null buffer would read undefined memory
                // and emit a fluent row for the wrong word.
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
            // No alignment test: `loadHalf` reads two bytes and assembles them,
            // exactly as every block decoder beside it does.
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

        /// The table's two sibling planes, for a packing that has them, each
        /// wrapped as its own page-aligned buffer with its own offset. `nil`
        /// when the scales are inside the block, which is every ggml packing.
        let planes: (scales: MetalGraphStep.WrappedWeight, biases: MetalGraphStep.WrappedWeight)?

        /// The geometry the gather turns a token identifier into a plane index
        /// with. Zero without planes, and unread there.
        let groupsPerRow: Int
        let groupSize: Int

        /// The two steps that end chained step `index`.
        ///
        /// The argmax writes `tokens[index]` and the gather reads it, so they are
        /// two dispatches rather than one: a threadgroup cannot wait for another
        /// threadgroup, and the reduction spans the whole vocabulary.
        ///
        /// - Complexity: O(1).
        func steps(at index: Int) -> [MetalGraphStep] {
            var gatherBindings = [
                MetalGraphStep.Binding(.buffer(table.buffer), at: 0),
                MetalGraphStep.Binding(.buffer(residual), at: 1),
                MetalGraphStep.Binding(.buffer(tokens), at: 3),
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
                        MetalGraphStep.Binding(.buffer(forbidden), at: 3),
                    ],
                    // `forbiddenCount` is zero here and never used: every
                    // submission restates it, because what a generation
                    // suppresses is a property of the generation and this is
                    // built once per model.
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
                    writes: [.buffer(residual)]),
            ]
        }
    }
}

extension MetalGraphStep {
    /// This step with its buffer slots remapped and its payload replaced.
    ///
    /// A chained step reads the N-wide twin of every table the host stages, and
    /// turns by a different one of them each time round; both are decided when
    /// the chain is built, so both are rewritten here rather than at encode time.
    ///
    /// - Complexity: O(*bindings*), which is at most six.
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
