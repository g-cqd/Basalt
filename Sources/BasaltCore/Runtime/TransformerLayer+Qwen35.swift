import func Foundation.cosf
import func Foundation.expf
import func Foundation.sinf

/// The two things Qwen3.5's full-attention blocks do that Llama's do not, and the linear-attention half-block.
extension TransformerLayer {
    // MARK: - Gated attention

    /// Splits a gated query projection into queries and gates.
    ///
    /// Each head's slice of the projection is its `headDimension` query values followed by its `headDimension`
    /// gate values, so the two are interleaved head by head and not stacked.
    func splitGatedQueries(
        _ projected: MutableTensor, tokens: Int, scratch: ScratchArena?
    ) throws(EngineError) -> (queries: MutableTensor, gate: MutableTensor) {
        let heads = architecture.headCount
        let dimension = architecture.headDimension
        let shape = try TensorShape([heads * dimension, tokens])
        var queries =
            scratch?.take(dataType: .float32, shape: shape)
            ?? MutableTensor(dataType: .float32, shape: shape)
        var gate =
            scratch?.take(dataType: .float32, shape: shape)
            ?? MutableTensor(dataType: .float32, shape: shape)
        projected.withSpan(of: Float.self) { source in
            queries.withMutableSpan(of: Float.self) { queryDestination in
                gate.withMutableSpan(of: Float.self) { gateDestination in
                    for slot in 0 ..< (tokens * heads) {
                        for element in 0 ..< dimension {
                            queryDestination[slot * dimension + element] =
                                source[slot * 2 * dimension + element]
                            gateDestination[slot * dimension + element] =
                                source[slot * 2 * dimension + dimension + element]
                        }
                    }
                }
            }
        }
        scratch?.give(projected)
        return (queries, gate)
    }

    /// `attended ← attended · sigmoid(gate)`, element by element.
    func applyOutputGate(_ gate: MutableTensor, to attended: inout MutableTensor) {
        gate.withSpan(of: Float.self) { gates in
            attended.withMutableSpan(of: Float.self) { values in
                for index in 0 ..< values.count {
                    values[index] *= 1 / (1 + expf(-gates[index]))
                }
            }
        }
    }

    // MARK: - Partial rotation

    /// Rotates the first `ropeDimension` elements of every head, pairing element `i` with `i + ropeDimension/2`,
    /// and leaves the rest of the head exactly as it was projected.
    func rotatePartially(
        _ input: consuming MutableTensor, positions: [Int], heads: Int, headDimension: Int,
        rotaryDimension: Int? = nil, scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        let rotated = rotaryDimension ?? architecture.ropeDimension
        let half = rotated / 2
        var output = input
        let frequencies = inverseFrequencies
        output.withMutableSpan(of: Float.self) { values in
            for (token, position) in positions.enumerated() {
                for pair in 0 ..< Swift.min(half, frequencies.count) {
                    let angle = Float(position) * frequencies[pair]
                    let cosine = cosf(angle)
                    let sine = sinf(angle)
                    for head in 0 ..< heads {
                        let base = (token * heads + head) * headDimension
                        let first = values[base + pair]
                        let second = values[base + pair + half]
                        values[base + pair] = first * cosine - second * sine
                        values[base + pair + half] = second * cosine + first * sine
                    }
                }
            }
        }
        return output
    }

    // MARK: - Linear attention

    /// The linear-attention sub-block and its residual add: normalise, project, run the recurrence, project
    /// back. `normalised` is returned for the caller to give back once the whole block is done.
    func linearAttentionHalf(
        hidden: TensorView, cache: any DecoderCache, scratch: ScratchArena?
    ) throws(EngineError) -> (output: MutableTensor, normalised: MutableTensor?) {
        guard let network = linearAttention, let linear = names.linearAttention,
            let gain = names.attentionNorm, let slot = recurrentSlot
        else {
            throw EngineError.unsupportedArchitecture(
                feature: "linear-attention block", detail: "block \(index) is not one")
        }
        guard let store = cache.recurrentState, store.shape.layerCount > slot,
            store.shape.geometry == network.geometry
        else {
            throw EngineError.unsupportedArchitecture(
                feature: "a cache without recurrent state",
                detail:
                    "block \(index) is a linear-attention block and the cache holds no state "
                    + "for it. A cache for a hybrid model is built from its architecture, which "
                    + "sizes both halves")
        }
        let tokens = hidden.shape.dimensions.dropFirst().reduce(1, *)
        let normalised = try normalise(hidden, gain: gain, scratch: scratch)
        let normalisedView = try normalised.view()
        let mixed = try project(normalisedView, by: linear.qkv, scratch: scratch)
        let gate = try project(normalisedView, by: linear.gate, scratch: scratch)
        let beta = try project(normalisedView, by: linear.beta, scratch: scratch)
        let alpha = try project(normalisedView, by: linear.alpha, scratch: scratch)
        let projections = GatedDeltaNet.Projections(
            mixed: try mixed.toFloat32Array(), gate: try gate.toFloat32Array(),
            beta: try beta.toFloat32Array(), alpha: try alpha.toFloat32Array())
        for tensor in [mixed, gate, beta, alpha] { scratch?.give(tensor) }

        let recurrence = try store.withState(ofRecurrentLayer: slot) {
            (convolution, delta) throws(EngineError) in
            try network.run(
                tokens: tokens, projections: projections, convolutionState: &convolution,
                deltaState: &delta)
        }
        let projected = try project(try recurrence.view(), by: linear.output, scratch: scratch)
        let afterAttention = try add(hidden, projected)
        return (afterAttention, normalised)
    }
}
