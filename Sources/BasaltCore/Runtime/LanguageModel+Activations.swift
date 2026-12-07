extension LanguageModel {
    /// The residual stream after each block, for `tokens` run from position 0 into a fresh `cache`: what activation
    /// steering and contrastive weight editing measure.
    ///
    /// `result[layer]` holds one row of `embeddingDimension` floats per position, position-major. Runs the uncompiled
    /// path — the computation every compiled region is held equal to — so it is slow (seconds per thousand tokens on a
    /// 9B model) and meant for collecting statistics, not serving. `positions` lets a caller keep only the rows it wants
    /// (the last token of each sample, or the tokens of the answer).
    ///
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` for an empty `tokens`, and whatever the layers throw.
    public func residualStreams(
        tokens: [Int], cache: any DecoderCache, positions keep: Set<Int>? = nil
    ) throws(EngineError) -> [[[Float]]] {
        guard !tokens.isEmpty else { throw EngineError.shapeMismatch(expected: [1], actual: [0]) }
        try cacheRequirements.validate(cache, tokenCount: tokens.count)
        let positions = Array(0 ..< tokens.count)
        let recurrent = try cacheRequirements.hostRecurrentState(in: cache)
        var hidden = try embed(tokens, scratch: nil)
        let perLayerInputs: [MutableTensor]? =
            if let ple = support.perLayerEmbedding {
                try PerLayerEmbeddings.compute(
                    tokens: tokens, hidden: try hidden.view(named: "hidden"), config: ple, weights: weights,
                    dispatcher: dispatcher)
            } else {
                nil
            }
        let width = architecture.embeddingDimension
        let rows = positions.filter { keep?.contains($0) ?? true }
        var streams: [[[Float]]] = []
        streams.reserveCapacity(layers.count)
        do throws(EngineError) {
            for (index, layer) in layers.enumerated() {
                let perLayer: TensorView? =
                    if let perLayerInputs, index < perLayerInputs.count {
                        try perLayerInputs[index].view(named: "ple.\(index)")
                    } else {
                        nil
                    }
                hidden = try layer.forward(
                    hidden: try hidden.view(named: "hidden"), positions: positions, cache: cache, scratch: nil,
                    perLayerInput: perLayer)
                let values = try hidden.toFloat32Array()
                streams.append(rows.map { row in Array(values[(row * width) ..< ((row + 1) * width)]) })
            }
            recurrent?.advance(by: tokens.count)
        } catch {
            cache.invalidateAfterFailure()
            throw error
        }
        return streams
    }
}
