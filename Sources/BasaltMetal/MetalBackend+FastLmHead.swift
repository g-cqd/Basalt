public import BasaltCore

extension MetalBackend {
    /// Builds a 2-stage zero-calibration `FastLmHead` directly from a model's `lm_head` weight view
    /// (`[hiddenDimension, vocabSize]`), using this backend's live `MetalContext`.
    public func makeFastLmHead(
        weights: TensorView,
        sketchDimension: Int = 64,
        candidateCount: Int = 256
    ) throws(EngineError) -> FastLmHead {
        try FastLmHead(
            weights: weights,
            on: self,
            candidateCount: candidateCount,
            sketchDimension: sketchDimension)
    }

    /// Evaluates greedy `argmax` over `head` for `hidden` (`elementCount == head.hiddenDimension`),
    /// returning the winning token ID, exact FP32 logit, and candidate verification telemetry.
    public func greedyTokenFast(
        hidden: TensorView,
        head: FastLmHead,
        exactFallback: Bool = true
    ) throws(EngineError) -> FastLmHead.Result {
        guard hidden.shape.elementCount == head.hiddenDimension else {
            throw EngineError.shapeMismatch(
                expected: [head.hiddenDimension], actual: [hidden.shape.elementCount])
        }
        let values = try hidden.materialisedFloat32()
        return try head.selectArgMax(hidden: values, exactFallback: exactFallback)
    }
}
