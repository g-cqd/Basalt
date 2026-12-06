import AemiKernels

import func Foundation.sqrt

/// First-class dense text & multimodal-backbone embedding runtime across all Basalt backends
/// (`ReferenceBackend`, `MetalBackend` compiled bidirectional/causal FlashAttention regions,
/// `AMXBackend`, `OzakiAMXBackend`, and `ANEGraphBackend`).
///
/// Unlike `LanguageModel`, `EmbeddingModel`:
/// - Does **not** require or materialise a vocabulary `lm_head` projection (`output.weight` / `lm_head.weight`),
///   loading pure encoder checkpoints directly without fake vocabulary heads;
/// - Supports both **bidirectional** encoder self-attention (`isBidirectional == true`) and **causal**
///   decoder-based embeddings (`Qwen3-Embedding`, `isBidirectional == false`);
/// - Applies `.cls`, `.mean`, `.lastToken`, or `.weightedMean` pooling, optional **Matryoshka**
///   prefix slicing (`matryoshkaDimension`, Kusupati et al., NeurIPS 2022), and exact FP64-accumulated
///   L2 normalisation (`v / max(||v||_2, 1e-12)`).
public struct EmbeddingModel: Sendable {
    public let architecture: ArchitectureMetadata
    public let support: ArchitectureSupport
    public let configuration: EmbeddingConfiguration
    public let outputDimension: Int

    let weights: ModelWeights
    let dispatcher: BackendDispatcher
    private let layers: [TransformerLayer]
    let cacheRequirements: DecoderCacheRequirements
    let embeddingName: String
    let outputNormName: String

    /// Compiled full-stack encoder/embedder regions keyed by sequence length `T`.
    public internal(set) var compiledEncoders: [Int: CompiledPrefill] = [:]

    private static let encoderConventions: [(embedding: String, norm: [String])] = [
        ("token_embd.weight", ["output_norm.weight", "token_embd_norm.weight"]),
        (
            "model.embed_tokens.weight",
            ["model.norm.weight", "model.final_layernorm.weight", "encoder.norm.weight"]
        ),
        (
            "embeddings.word_embeddings.weight",
            ["final_norm.weight", "embeddings.LayerNorm.weight"]
        ),
        (
            "model.embeddings.tok_embeddings.weight",
            ["model.final_norm.weight", "final_norm.weight"]
        )
    ]

    public init(
        weights: ModelWeights,
        dispatcher: BackendDispatcher,
        configuration: EmbeddingConfiguration = .encoderMean(),
        layerCount: Int? = nil,
        scaling: RotaryScaling? = nil,
        allowLayerVariation: Bool = false
    ) throws(EngineError) {
        let depth = layerCount ?? weights.architecture.layerCount
        guard depth > 0, depth <= weights.architecture.layerCount else {
            throw EngineError.invalidShape(dimensions: [depth, weights.architecture.layerCount])
        }
        let width = weights.architecture.embeddingDimension
        let outDim = configuration.matryoshkaDimension ?? width
        guard outDim > 0, outDim <= width else {
            throw EngineError.invalidShape(dimensions: [outDim, width])
        }

        let support = try ArchitectureSupport(
            of: weights, scaling: scaling, allowLayerVariation: allowLayerVariation)
        var resolvedEmb: String?
        var resolvedNorm: String?
        for c in Self.encoderConventions where weights.contains(c.embedding) {
            resolvedEmb = c.embedding
            resolvedNorm = c.norm.first(where: weights.contains)
            break
        }
        guard let embName = resolvedEmb else {
            throw EngineError.missingTensor(name: Self.encoderConventions[0].embedding)
        }
        guard let normName = resolvedNorm else {
            throw EngineError.missingTensor(name: Self.encoderConventions[0].norm[0])
        }

        var builtLayers: [TransformerLayer] = []
        builtLayers.reserveCapacity(depth)
        for index in 0 ..< depth {
            builtLayers.append(
                try TransformerLayer(
                    layer: index, of: weights, dispatcher: dispatcher, support: support))
        }

        self.cacheRequirements = try DecoderCacheRequirements(
            architecture: weights.architecture, depth: depth, support: support)
        self.architecture = weights.architecture
        self.support = support
        self.configuration = configuration
        self.outputDimension = outDim
        self.weights = weights
        self.dispatcher = dispatcher
        self.layers = builtLayers
        self.embeddingName = embName
        self.outputNormName = normName
    }

    public var layerCount: Int { layers.count }

    /// Compiles full-stack regions (bidirectional or causal according to `configuration.isBidirectional`)
    /// for each requested sequence width `T` over `cache` (e.g. `MetalKeyValueCache`).
    public func preparingLengths(
        _ lengths: [Int], over cache: any KeyValueCache
    ) async -> (model: EmbeddingModel, declined: [String]) {
        var prepared = self
        var declined: [String] = []
        for length in Set(lengths).sorted() where length >= 1 {
            do {
                let graph = try DecodeGraph.lower(
                    of: weights, support: support, layerCount: layerCount,
                    outputNorm: outputNormName, head: nil, tokenCount: length,
                    isBidirectional: configuration.isBidirectional)
                let plan = dispatcher.plan(graph)
                guard plan.fallbackNodes.isEmpty, plan.regions.count == 1,
                    let region = plan.regions.first, region.nodes.count == graph.nodes.count,
                    let compiler = dispatcher.backends.lazy
                        .compactMap({ $0 as? any GraphBackend })
                        .first(where: { $0.identifier == region.backend })
                else {
                    declined.append("\(length) tokens: graph partitioned across backends")
                    continue
                }
                let compiled = try await compiler.compile(graph)
                guard compiled.accepts(cache) else {
                    declined.append("\(length) tokens: compiled region rejected cache")
                    continue
                }
                let enc = try CompiledPrefill(
                    compiled: compiled, weights: weights, embedding: embeddingName,
                    support: support, tokenCount: length, nodeCount: graph.nodes.count)
                prepared.compiledEncoders[length] = enc
            } catch {
                declined.append("\(length) tokens: \(error)")
            }
        }
        return (prepared, declined)
    }

    /// Embeds `tokens` into a dense `[outputDimension]` vector, resetting `cache` beforehand so
    /// a single preallocated `DecoderCache` can embed thousands of documents with zero allocations!
    public func embed(
        tokens: [Int], positions: [Int]? = nil, cache: any DecoderCache,
        scratch: ScratchArena? = nil
    ) throws(EngineError) -> [Float] {
        guard !tokens.isEmpty else {
            throw EngineError.invalidShape(dimensions: [0])
        }
        let pos = positions ?? Array(0 ..< tokens.count)
        guard pos.count == tokens.count else {
            throw EngineError.shapeMismatch(expected: [tokens.count], actual: [pos.count])
        }
        cache.reset()

        let states: MutableTensor
        if let uniform = cache as? any KeyValueCache,
            let compiled = compiledEncoders[tokens.count], compiled.accepts(uniform)
        {
            try cacheRequirements.validate(cache, tokenCount: tokens.count)
            states = try compiled.normalisedStates(
                tokens: tokens, positions: pos, cache: uniform)
        } else {
            states = try contextualisedStates(
                tokens: tokens, positions: pos, cache: cache, scratch: scratch)
        }
        let result = Self.poolAndNormalise(
            states: states, tokenCount: tokens.count, width: architecture.embeddingDimension,
            configuration: configuration, outputDimension: outputDimension)
        return result
    }

    /// Batch-embeds multiple sequences sequentially reusing a single `cache` and optional `scratch`.
    public func embedBatch(
        _ batch: [[Int]], cache: any DecoderCache, scratch: ScratchArena? = nil
    ) throws(EngineError) -> [[Float]] {
        var results: [[Float]] = []
        results.reserveCapacity(batch.count)
        for tokens in batch {
            results.append(try embed(tokens: tokens, cache: cache, scratch: scratch))
        }
        return results
    }

    /// Cosine similarity between two embeddings using `AemiKernels` NEON/AVX2 SIMD dot product and L2 norm.
    public static func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
        let n = Swift.min(a.count, b.count)
        guard n > 0 else { return 0 }
        let (dot, na, nb): (Float, Float, Float) = a.withUnsafeBufferPointer { aBuf in
            b.withUnsafeBufferPointer { bBuf in
                guard let ap = aBuf.baseAddress, let bp = bBuf.baseAddress else { return (0, 0, 0) }
                return (
                    unsafe AemiKernels.dotFloat(ap, bp, count: n),
                    unsafe AemiKernels.l2NormSquaredFloat(ap, count: n),
                    unsafe AemiKernels.l2NormSquaredFloat(bp, count: n)
                )
            }
        }
        let denom = sqrt(Double(na) * Double(nb))
        return denom > 0 ? Float(Double(dot) / denom) : 0
    }

    private func contextualisedStates(
        tokens: [Int], positions: [Int], cache: any DecoderCache, scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        try cacheRequirements.validate(cache, tokenCount: tokens.count)
        let recurrent = try cacheRequirements.hostRecurrentState(in: cache)
        var hidden = try gatherEmbeddings(tokens, scratch: scratch)
        let perLayerInputs: [MutableTensor]? =
            if let ple = support.perLayerEmbedding {
                try PerLayerEmbeddings.compute(
                    tokens: tokens, hidden: try hidden.view(named: "hidden"),
                    config: ple, weights: weights, dispatcher: dispatcher)
            } else {
                nil
            }
        do throws(EngineError) {
            for (idx, layer) in layers.enumerated() {
                let pleView: TensorView? =
                    if let perLayerInputs, idx < perLayerInputs.count {
                        try perLayerInputs[idx].view(named: "ple.\(idx)")
                    } else {
                        nil
                    }
                let next = try layer.forward(
                    hidden: try hidden.view(named: "hidden"), positions: positions, cache: cache,
                    scratch: scratch, isBidirectional: configuration.isBidirectional,
                    perLayerInput: pleView)
                scratch?.give(hidden)
                hidden = next
            }
            recurrent?.advance(by: tokens.count)
            let req = try NormalisationRequest(
                input: try hidden.view(named: "hidden"),
                gain: try weights.view(of: outputNormName),
                epsilon: architecture.normEpsilon)
            var out =
                scratch?.take(dataType: .float32, shape: hidden.shape)
                ?? MutableTensor(dataType: .float32, shape: hidden.shape)
            try dispatcher.backend(for: req.descriptor).rmsNorm(req, into: &out)
            scratch?.give(hidden)
            return out
        } catch {
            cache.invalidateAfterFailure()
            throw error
        }
    }

    private func gatherEmbeddings(
        _ tokens: [Int], scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        let width = architecture.embeddingDimension
        let table = try weights.view(of: embeddingName)
        let shape = try TensorShape([width, tokens.count])
        var hidden =
            scratch?.take(dataType: .float32, shape: shape)
            ?? MutableTensor(dataType: .float32, shape: shape)
        var row = MutableTensor(dataType: .float32, shape: try TensorShape([width]))
        for (idx, token) in tokens.enumerated() {
            guard token >= 0, token < architecture.vocabularySize else {
                throw EngineError.shapeMismatch(
                    expected: [architecture.vocabularySize], actual: [token])
            }
            try LanguageModel.gather(
                token: token, from: table, scale: support.embeddingScale,
                index: idx, into: &hidden, row: &row)
        }
        return hidden
    }

    static func poolAndNormalise(
        states: MutableTensor, tokenCount: Int, width: Int,
        configuration: EmbeddingConfiguration, outputDimension: Int
    ) -> [Float] {
        var accum = [Double](repeating: 0, count: outputDimension)
        states.withSpan(of: Float.self) { buf in
            switch configuration.pooling {
                case .cls:
                    for c in 0 ..< outputDimension { accum[c] = Double(buf[c]) }
                case .lastToken:
                    let base = (tokenCount - 1) * width
                    for c in 0 ..< outputDimension { accum[c] = Double(buf[base + c]) }
                case .mean:
                    let inv = 1.0 / Double(tokenCount)
                    for t in 0 ..< tokenCount {
                        let base = t * width
                        for c in 0 ..< outputDimension { accum[c] += Double(buf[base + c]) }
                    }
                    for c in 0 ..< outputDimension { accum[c] *= inv }
                case .weightedMean:
                    let denom = Double(tokenCount * (tokenCount + 1)) * 0.5
                    for t in 0 ..< tokenCount {
                        let w = Double(t + 1) / denom
                        let base = t * width
                        for c in 0 ..< outputDimension { accum[c] += w * Double(buf[base + c]) }
                    }
            }
        }
        if configuration.l2Normalise {
            var normSq = 0.0
            for c in 0 ..< outputDimension { normSq += accum[c] * accum[c] }
            let invNorm = 1.0 / Swift.max(sqrt(normSq), 1e-12)
            return accum.map { Float($0 * invNorm) }
        }
        return accum.map { Float($0) }
    }
}
