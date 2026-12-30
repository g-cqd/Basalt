public import BasaltCore
public import BasaltMetal

extension BasaltEngineSession {
    /// Minimum vocabulary size at which 2-stage `FastLmHead` screening beats full-vocabulary GEMV.
    public static let fastLmHeadMinVocab = 4_096

    /// Evaluates greedy next-token selection using a lazily-built 2-stage `FastLmHead` when supported
    /// (`vocabularySize >= 4_096` and Metal active), falling back cleanly to exact `lm_head` otherwise.
    public func greedyNextTokenFast(
        hidden: TensorView,
        cachedHead: inout FastLmHead?,
        sketchDimension: Int = 64,
        candidateCount: Int = 256,
        exactFallback: Bool = true
    ) throws(EngineError) -> (token: Int, usedFastPath: Bool) {
        if cachedHead == nil, model.architecture.vocabularySize >= Self.fastLmHeadMinVocab {
            cachedHead = makeFastLmHead(
                sketchDimension: sketchDimension, candidateCount: candidateCount)
        }
        if let metal, let head = cachedHead {
            let result = try metal.greedyTokenFast(
                hidden: hidden, head: head, exactFallback: exactFallback)
            return (token: result.tokenID, usedFastPath: true)
        }
        guard
            let weights = Self.resolveOutputHeadWeights(
                in: baseWeights, tiesWordEmbeddings: model.tiesWordEmbeddings)
        else {
            throw EngineError.missingTensor(name: "output.weight")
        }
        if let metal {
            return try metal.greedyTokenFastOrExact(
                hidden: hidden, weights: weights, cachedHead: nil, exactFallback: exactFallback)
        }
        let token = try Self.greedyTokenCPUExact(hidden: hidden, weights: weights)
        return (token: token, usedFastPath: false)
    }

    private static func resolveOutputHeadWeights(
        in weights: ModelWeights, tiesWordEmbeddings: Bool
    ) -> TensorView? {
        let conventions: [(embedding: String, head: String)] = [
            ("token_embd.weight", "output.weight"),
            ("model.embed_tokens.weight", "lm_head.weight")
        ]
        for pair in conventions where weights.contains(pair.embedding) {
            let name = (!tiesWordEmbeddings && weights.contains(pair.head)) ? pair.head : pair.embedding
            return try? weights.view(of: name)
        }
        return nil
    }

    private static func greedyTokenCPUExact(
        hidden: TensorView, weights: TensorView
    ) throws(EngineError) -> Int {
        guard weights.shape.rank == 2 else {
            throw EngineError.invalidShape(dimensions: weights.shape.dimensions)
        }
        let dim = weights.shape.dimensions[0]
        let vocab = weights.shape.dimensions[1]
        guard hidden.shape.elementCount == dim else {
            throw EngineError.shapeMismatch(expected: [dim], actual: [hidden.shape.elementCount])
        }
        let x = try hidden.materialisedFloat32()
        var wF32 = MutableTensor(dataType: .float32, shape: weights.shape)
        try BlockDequantiser.dequantise(weights, into: &wF32)
        let w = try wF32.toFloat32Array()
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
        return bestTok
    }
}
