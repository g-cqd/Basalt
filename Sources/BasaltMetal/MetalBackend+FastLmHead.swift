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

    /// Non-throwing convenience wrapper returning `nil` when `weights` uses an unsupported quantisation
    /// or layout so session initialization never fails when opting into `FastLmHead`.
    public func makeFastLmHeadIfSupported(
        weights: TensorView,
        sketchDimension: Int = 64,
        candidateCount: Int = 256
    ) -> FastLmHead? {
        try? makeFastLmHead(
            weights: weights,
            sketchDimension: sketchDimension,
            candidateCount: candidateCount)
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

    /// Evaluates greedy `argmax` across `rowCount` contiguous hidden rows (`[hiddenDimension, rowCount]`)
    /// through `head` for speculative draft verification (`DFlash2` / `EAGLE-3` verifying `K = 4..8` positions).
    public func greedyTokensFastBatch(
        hiddenRows: TensorView,
        rowCount: Int,
        head: FastLmHead,
        exactFallback: Bool = true
    ) throws(EngineError) -> [FastLmHead.Result] {
        guard rowCount > 0 else {
            throw EngineError.invalidShape(dimensions: [rowCount])
        }
        let dim = head.hiddenDimension
        let expected = rowCount * dim
        guard hiddenRows.shape.elementCount == expected else {
            throw EngineError.shapeMismatch(
                expected: [expected], actual: [hiddenRows.shape.elementCount])
        }
        let allValues = try hiddenRows.materialisedFloat32()
        var results: [FastLmHead.Result] = []
        results.reserveCapacity(rowCount)
        for row in 0 ..< rowCount {
            let start = row * dim
            let slice = Array(allValues[start ..< (start + dim)])
            results.append(try head.selectArgMax(hidden: slice, exactFallback: exactFallback))
        }
        return results
    }

    /// Seamless greedy token selector: dispatches through `cachedHead` (`FastLmHead`) when prebuilt,
    /// otherwise falls back cleanly to exact Metal `matrixMultiply` + `argmax` (or CPU dequantized dot
    /// product if `weights.quantisation` has no Metal GEMV kernel).
    public func greedyTokenFastOrExact(
        hidden: TensorView,
        weights: TensorView,
        cachedHead: FastLmHead?,
        exactFallback: Bool = true
    ) throws(EngineError) -> (token: Int, usedFastPath: Bool) {
        if let cachedHead {
            let result = try greedyTokenFast(
                hidden: hidden, head: cachedHead, exactFallback: exactFallback)
            return (token: result.tokenID, usedFastPath: true)
        }
        let request = try MatrixMultiplyRequest(input: hidden, weights: weights)
        var out = MutableTensor(dataType: .float32, shape: request.outputShape)
        do {
            try matrixMultiply(request, into: &out)
            let logits = try out.toFloat32Array()
            return (token: try argmax(of: logits), usedFastPath: false)
        } catch {
            let x = try hidden.materialisedFloat32()
            var wF32 = MutableTensor(dataType: .float32, shape: weights.shape)
            try BlockDequantiser.dequantise(weights, into: &wF32)
            let w = try wF32.toFloat32Array()
            let dim = request.descriptor.inner
            let vocab = request.descriptor.columns
            var bestTok = 0
            var bestVal: Float = -.infinity
            for r in 0 ..< vocab {
                let base = r * dim
                var acc: Float = 0
                for c in 0 ..< dim { acc += x[c] * w[base + c] }
                if acc > bestVal {
                    bestVal = acc
                    bestTok = r
                }
            }
            return (token: bestTok, usedFastPath: false)
        }
    }
}
