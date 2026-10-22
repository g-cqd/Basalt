import func Foundation.expf

extension GatedDeltaNet {
    /// Reads the block's per-channel and per-head vectors out of the file once, into the layout the recurrence
    /// walks. They are a few hundred kilobytes a block and are read for every token.
    init(
        names: LinearAttentionTensorNames, geometry: LinearAttentionGeometry, epsilon: Float,
        weights: ModelWeights
    ) throws(EngineError) {
        let channels = geometry.convolutionChannels
        let width = geometry.convolutionWidth
        func floats(_ name: String, count: Int) throws(EngineError) -> [Float] {
            let values = try weights.view(of: name).materialisedFloat32()
            guard values.count == count else {
                throw EngineError.shapeMismatch(expected: [count], actual: [values.count])
            }
            return values
        }
        // Stored channel by channel, a channel's taps together; the loop wants a tap's channels together.
        let stored = try floats(names.convolution, count: channels * width)
        var taps = [Float](repeating: 0, count: channels * width)
        for channel in 0 ..< channels {
            for tap in 0 ..< width { taps[tap * channels + channel] = stored[channel * width + tap] }
        }
        var rate = try floats(names.decay, count: geometry.valueHeadCount)
        if names.decayIsLogarithm {
            for head in rate.indices { rate[head] = -expf(rate[head]) }
        }
        self.init(
            geometry: geometry, epsilon: epsilon, convolutionTaps: taps,
            timeStepBias: try floats(names.timeStepBias, count: geometry.valueHeadCount),
            decayRate: rate,
            normalisationGain: try floats(names.norm, count: geometry.valueHeadDimension))
    }
}
