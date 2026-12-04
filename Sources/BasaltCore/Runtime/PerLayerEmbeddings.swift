/// Per-layer embedding (PLE) configuration for checkpoints (e.g. Gemma 4 E2B/E4B) that condition every
/// transformer block on a per-layer token embedding combined with a projection of the initial hidden state.
public struct PerLayerEmbeddingConfig: Sendable, Hashable {
    public let width: Int
    public let tokenEmbeddingName: String
    public let modelProjectionName: String
    public let projectionNormName: String

    public init(
        width: Int, tokenEmbeddingName: String, modelProjectionName: String,
        projectionNormName: String
    ) {
        self.width = width
        self.tokenEmbeddingName = tokenEmbeddingName
        self.modelProjectionName = modelProjectionName
        self.projectionNormName = projectionNormName
    }

    /// Resolves the checkpoint's per-layer embedding tensors, or `nil` if the checkpoint has none.
    public static func resolve(in weights: ModelWeights) throws(EngineError) -> Self? {
        let family = weights.architecture.architecture
        let width =
            weights.metadata.first(of: [
                "\(family).embedding_length_per_layer_input",
                "hidden_size_per_layer_input"
            ])?
            .intValue ?? 0
        let gguf = (
            tok: "per_layer_token_embd.weight",
            proj: "per_layer_model_proj.weight",
            norm: "per_layer_proj_norm.weight"
        )
        let hf = (
            tok: "model.embed_tokens_per_layer.weight",
            proj: "model.per_layer_model_projection.weight",
            norm: "model.per_layer_projection_norm.weight"
        )
        let chosen: (tok: String, proj: String, norm: String)?
        if weights.contains(gguf.tok) {
            chosen = gguf
        } else if weights.contains(hf.tok) {
            chosen = hf
        } else {
            chosen = nil
        }
        guard let names = chosen else { return nil }
        guard width > 0 else {
            throw EngineError.missingMetadata(key: "\(family).embedding_length_per_layer_input")
        }
        guard weights.contains(names.proj) else {
            throw EngineError.missingTensor(name: names.proj)
        }
        guard weights.contains(names.norm) else {
            throw EngineError.missingTensor(name: names.norm)
        }
        return Self(
            width: width, tokenEmbeddingName: names.tok, modelProjectionName: names.proj,
            projectionNormName: names.norm)
    }
}

/// Computes Gemma 4 per-layer inputs `P[layer]` (`[pleWidth, tokens]`, fp32) once per forward pass from
/// `tokens` and the scaled initial hidden embeddings `inpL` (`[embeddingDimension, tokens]`).
///
/// For single-token decode (and small batches), `compute` multiplies `hidden` against the BF16
/// `per_layer_model_proj` directly on CPU with unrolled FP32 FMAs (avoiding a full Metal submission,
/// buffer allocation, and BF16→FP16 conversion on every decode step!). For large prefill chunks it
/// delegates to `dispatcher`.
enum PerLayerEmbeddings {
    static func compute(
        tokens: [Int], hidden: TensorView, config: PerLayerEmbeddingConfig,
        weights: ModelWeights, dispatcher: BackendDispatcher,
        layerRange: Range<Int>? = nil
    ) throws(EngineError) -> [MutableTensor] {
        let arch = weights.architecture
        let nLayer = arch.layerCount
        let range = layerRange ?? (0 ..< nLayer)
        let activeLayers = range.count
        let nTokens = tokens.count
        let pleWidth = config.width
        let totalPleWidth = pleWidth * nLayer
        let tokScale = Float(pleWidth).squareRoot() / Float(2.0).squareRoot()
        let projScale = 1.0 / Float(arch.embeddingDimension).squareRoot()
        let invSqrt2 = 1.0 / Float(2.0).squareRoot()
        let projEps = arch.normEpsilon / (projScale * projScale)

        // 1. Gather per-layer token embeddings for `range` only.
        let tokTable = try weights.view(of: config.tokenEmbeddingName)
        let activeWidth = pleWidth * activeLayers
        let layerOffset = range.lowerBound * pleWidth
        var tokRows = [Float](repeating: 0, count: activeWidth * nTokens)
        var rowBuf = MutableTensor(dataType: .float32, shape: try TensorShape([totalPleWidth]))
        for (t, token) in tokens.enumerated() {
            guard token >= 0, token < arch.vocabularySize else {
                throw EngineError.shapeMismatch(expected: [arch.vocabularySize], actual: [token])
            }
            try BlockDequantiser.dequantise(try tokTable.rows(token ..< (token + 1)), into: &rowBuf)
            rowBuf.withSpan(of: Float.self) { vals in
                let dstBase = t * activeWidth
                for i in 0 ..< activeWidth {
                    tokRows[dstBase + i] = vals[layerOffset + i] * tokScale
                }
            }
        }

        // 2. Project initial hidden states using only the rows for `range`: [activeWidth, nTokens]
        let fullProj = try weights.view(of: config.modelProjectionName)
        let projWeights =
            (range.lowerBound == 0 && range.upperBound == nLayer)
            ? fullProj
            : try fullProj.rows(layerOffset ..< (layerOffset + activeWidth))
        let projReq = try MatrixMultiplyRequest(input: hidden, weights: projWeights)
        var projected = MutableTensor(dataType: .float32, shape: projReq.outputShape)
        try dispatcher.backend(for: projReq.descriptor).matrixMultiply(projReq, into: &projected)
        let projVals = try projected.toFloat32Array()

        // 3. Per-(token, layer) RMSNorm with projEps, multiply by proj_norm * (1/sqrt(2)), add tokRows.
        let normGain = try weights.view(of: config.projectionNormName).materialisedFloat32()
        guard normGain.count == pleWidth else {
            throw EngineError.shapeMismatch(expected: [pleWidth], actual: [normGain.count])
        }
        var perLayer: [MutableTensor] = []
        perLayer.reserveCapacity(activeLayers)
        let layerShape = try TensorShape([pleWidth, nTokens])
        for relLayer in 0 ..< activeLayers {
            var tensor = MutableTensor(dataType: .float32, shape: layerShape)
            tensor.withMutableSpan(of: Float.self) { dst in
                for t in 0 ..< nTokens {
                    let srcBase = t * activeWidth + relLayer * pleWidth
                    var sumSq: Float = 0
                    for i in 0 ..< pleWidth {
                        let v = projVals[srcBase + i]
                        sumSq += v * v
                    }
                    let invRms = 1.0 / (sumSq / Float(pleWidth) + projEps).squareRoot()
                    let dstBase = t * pleWidth
                    for i in 0 ..< pleWidth {
                        let normed = projVals[srcBase + i] * invRms * normGain[i] * invSqrt2
                        dst[dstBase + i] = normed + tokRows[srcBase + i]
                    }
                }
            }
            perLayer.append(tensor)
        }
        return perLayer
    }

    /// Gathers and scales per-layer token embeddings (`[pleWidth * layerRange.count, tokens]`) on CPU
    /// so the compiled graph can project `per_layer_model_proj` + RMSNorm + add entirely on GPU!
    static func gatherTokenRows(
        tokens: [Int], config: PerLayerEmbeddingConfig, weights: ModelWeights,
        layerRange: Range<Int>, into destination: inout MutableTensor, rowBuffer: inout MutableTensor
    ) throws(EngineError) {
        let arch = weights.architecture
        let pleWidth = config.width
        let activeWidth = pleWidth * layerRange.count
        let layerOffset = layerRange.lowerBound * pleWidth
        let tokScale = Float(pleWidth).squareRoot() / Float(2.0).squareRoot()
        let tokTable = try weights.view(of: config.tokenEmbeddingName)
        for (t, token) in tokens.enumerated() {
            guard token >= 0, token < arch.vocabularySize else {
                throw EngineError.shapeMismatch(expected: [arch.vocabularySize], actual: [token])
            }
            try BlockDequantiser.dequantise(
                try tokTable.rows(token ..< (token + 1)), into: &rowBuffer)
            rowBuffer.withSpan(of: Float.self) { vals in
                destination.withMutableSpan(of: Float.self) { dst in
                    let dstBase = t * activeWidth
                    for i in 0 ..< activeWidth {
                        dst[dstBase + i] = vals[layerOffset + i] * tokScale
                    }
                }
            }
        }
    }

    /// Emits `per_layer_model_proj` + RMSNorm + `tokRows` addition + per-layer slicing directly INSIDE
    /// a `DecodeGraph`, keeping the projection weights resident on GPU across all steps with ZERO extra
    /// host-device submissions!
    static func emitGraphNodes(
        into builder: inout DecodeGraphBuilder,
        hidden: String,
        config: PerLayerEmbeddingConfig,
        weights: ModelWeights,
        layerRange: Range<Int>,
        tokenCount: Int
    ) throws(EngineError) -> [Int: String] {
        let arch = weights.architecture
        let nLayer = arch.layerCount
        let activeLayers = layerRange.count
        let pleWidth = config.width
        let activeWidth = pleWidth * activeLayers
        let layerOffset = layerRange.lowerBound * pleWidth
        let projScale = 1.0 / Float(arch.embeddingDimension).squareRoot()
        let invSqrt2 = 1.0 / Float(2.0).squareRoot()
        let projEps = arch.normEpsilon / (projScale * projScale)

        // 1. Project hidden -> [activeWidth, tokenCount] on GPU using resident weights!
        let fullProj = try weights.view(of: config.modelProjectionName)
        let projWeights =
            (layerRange.lowerBound == 0 && layerRange.upperBound == nLayer)
            ? fullProj
            : try fullProj.rows(layerOffset ..< (layerOffset + activeWidth))
        let projName = try builder.emit(
            .matmul, [hidden, builder.constant(projWeights)],
            named: "ple.projected", shape: [activeWidth, tokenCount],
            attributes: GraphAttributes(transposeRight: true))

        // 2. RMSNorm per-(layer, token) over width `pleWidth` with pre-scaled gain `proj_norm * (1/sqrt(2))`!
        let rawGain = try weights.view(of: config.projectionNormName).materialisedFloat32()
        guard rawGain.count == pleWidth else {
            throw EngineError.shapeMismatch(expected: [pleWidth], actual: [rawGain.count])
        }
        var scaledGain = MutableTensor(
            dataType: .float32, shape: try TensorShape([pleWidth]))
        scaledGain.withMutableSpan(of: Float.self) { dst in
            for i in 0 ..< pleWidth { dst[i] = rawGain[i] * invSqrt2 }
        }
        let gainView = try scaledGain.view(named: "ple.proj_norm_scaled")
        let normed = try builder.emit(
            .rmsNorm, [projName, builder.constant(gainView)],
            named: "ple.proj_normed", shape: [pleWidth, activeLayers * tokenCount],
            attributes: GraphAttributes(epsilon: projEps))

        // 3. Add staged per-layer token embeddings (`ple.tok` input, `[activeWidth, tokenCount]`).
        let combined = try builder.emit(
            .add, [normed, DecodeGraph.perLayerTokenInputName],
            named: "ple.combined", shape: [activeWidth, tokenCount])

        // 4. Slice each layer's `[pleWidth, tokenCount]` from `[activeLayers * pleWidth, tokenCount]` on GPU!
        var byLayer: [Int: String] = [:]
        byLayer.reserveCapacity(activeLayers)
        if activeLayers == 1 {
            byLayer[layerRange.lowerBound] = combined
        } else {
            for (rel, layer) in layerRange.enumerated() {
                let sliceName = try builder.emit(
                    .querySplit, [combined], named: DecodeGraph.perLayerInputName(layer),
                    shape: [pleWidth, tokenCount],
                    attributes: GraphAttributes(
                        headDimension: pleWidth, headCount: 1, rowLength: activeLayers, part: rel))
                byLayer[layer] = sliceName
            }
        }
        return byLayer
    }
}
