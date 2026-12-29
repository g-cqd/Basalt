import func Foundation.tanhf

/// What this runtime can honour about a checkpoint, decided once at load; every architectural feature is either implemented or refused by name (see `refusableFeatures`).
public struct ArchitectureSupport: Sendable, Hashable {
    public let scaling: RotaryScaling

    /// Whole-model rotary series; prefer `rotary` when the block is known (Gemma 3 differs per block).
    public let inverseFrequencies: [Float]

    /// Per-block rotary series; Gemma 3 uses two series and a pattern, not one.
    public let rotary: LayerRotaryFrequencies

    public let attentionScale: Float

    /// `sqrtf` computed in fp32 to match llama.cpp bit-for-bit (the reference impl rounds through bf16 first and differs in the last few bits).
    public let embeddingScale: Float

    /// Final logit multiplier applied before `finalLogitSoftcap` (`<family>.logit_scale`, e.g. `0.196116` on Muse-Glimmer / Command-R; `1` when absent).
    public let logitScale: Float

    /// Applied as `cap · tanh(logits / cap)` once, after the output projection (and after `logitScale`).
    public let finalLogitSoftcap: Float?

    /// Applied inside the softmax reduction via `SoftmaxRequest.softcap`, not by the block — no point in the block's own code holds raw scores before the softmax runs.
    public let attentionLogitSoftcap: Float?

    /// Per-block sliding-window width (`nil` when no local window is active; for alternating local/global models,
    /// `localWindow(ofLayer:)` returns `slidingWindow` on local blocks and `nil` on global blocks).
    public let slidingWindow: Int?

    /// `true` on local sliding-window layers (`sliding_window_pattern` / `layer_types`), empty when all layers share `slidingWindow`.
    public let localWindowLayers: [Bool]

    /// Per-layer attention geometry resolved across all trunk blocks.
    public let layerGeometries: [AttentionLayerGeometry?]

    /// Shared-KV source map: for each block `l`, `sharedKVSourceLayer[l]` is the earlier layer whose
    /// KV cache slot block `l` reads (without writing its own), or `nil` when block `l` owns its KV.
    public let sharedKVSourceLayer: [Int?]

    /// Number of trunk blocks that own distinct KV cache slots (strictly less than `layerCount` when
    /// `shared_kv_layers > 0`, e.g. 15 for Gemma 4 E2B's 35 layers with 20 shared KV layers).
    public let kvOwnerLayerCount: Int

    /// `true` for Gemma 4, which applies gain-free RMSNorm to `V` before caching and omits `1/sqrt(d)`
    /// attention logit scaling (`attention_scale = 1.0`).
    public let usesGemma4Attention: Bool

    /// Per-layer embedding configuration when present (`per_layer_token_embd.weight` etc.).
    public let perLayerEmbedding: PerLayerEmbeddingConfig?

    public func localWindow(ofLayer layer: Int) -> Int? {
        guard let window = slidingWindow, window > 0 else { return nil }
        if localWindowLayers.isEmpty { return window }
        return layer >= 0 && layer < localWindowLayers.count && localWindowLayers[layer] ? window : nil
    }

    /// Returns the KV cache slot read by `layer`, following shared-KV indirection when active.
    public func kvCacheSlot(ofLayer layer: Int, architecture: ArchitectureMetadata) -> Int {
        let source =
            layer >= 0 && layer < sharedKVSourceLayer.count
            ? (sharedKVSourceLayer[layer] ?? layer) : layer
        return architecture.attentionSlot(ofLayer: source) ?? source
    }

    /// `true` when `layer` computes and appends its own K/V tensors (false for shared-KV consumer layers).
    public func ownsKV(atLayer layer: Int) -> Bool {
        layer >= 0 && layer < sharedKVSourceLayer.count ? sharedKVSourceLayer[layer] == nil : true
    }

    /// Applies `<family>.logit_scale` followed by `final_logit_softcapping` in fp32 across `values`,
    /// shared across `LanguageModel.project`, `CompiledDecoder`, and `HybridVerifyRegion` for bit-exact parity.
    public func postprocessLogits(_ values: inout MutableSpan<Float>) {
        let scale = logitScale
        let cap = finalLogitSoftcap ?? 0
        if scale != 1 {
            for index in 0 ..< values.count {
                values[index] *= scale
            }
        }
        if cap != 0 {
            let reciprocal = 1 / cap
            for index in 0 ..< values.count {
                values[index] = cap * tanhf(values[index] * reciprocal)
            }
        }
    }

    /// Array overload of ``postprocessLogits(_:)`` for compiled/verified host logit buffers.
    public func postprocessLogits(_ values: inout [Float]) {
        let scale = logitScale
        let cap = finalLogitSoftcap ?? 0
        if scale != 1 {
            for index in values.indices {
                values[index] *= scale
            }
        }
        if cap != 0 {
            let reciprocal = 1 / cap
            for index in values.indices {
                values[index] = cap * tanhf(values[index] * reciprocal)
            }
        }
    }

    /// Every feature this runtime refuses, in the wording its refusals use; kept in sync with the actual throw sites by a set-equality test.
    public static let refusableFeatures: [String] =
        [
            "an empty vocabulary",
            "sliding-window attention",
            "per-layer attention geometry",
            "per-layer embeddings",
            "key/value cache sharing across layers",
            "partial RoPE",
            "per-layer rotary bases",
            "mixture-of-experts routing",
            "layer normalisation with a bias",
            "a block that normalises neither before nor after its sub-blocks",
            "attention bias",
            "feed-forward bias"
        ] + RotaryScaling.refusableFeatures

    /// Decides whether this runtime can run `weights`; `scaling`, if given, overrides the checkpoint's own declared scheme.
    /// Set `allowLayerVariation: true` to enable Roadmap 0027 host execution of per-layer attention geometry and per-layer sliding-window masks.
    public init(
        of weights: ModelWeights, scaling: RotaryScaling? = nil,
        allowLayerVariation: Bool = false
    ) throws(EngineError) {
        let architecture = weights.architecture
        let family = architecture.architecture
        let metadata = weights.metadata
        func key(_ suffix: String) -> String { "\(family).\(suffix)" }

        guard architecture.headDimension > 0, architecture.headDimension % 2 == 0 else {
            throw EngineError.invalidShape(dimensions: [architecture.headDimension])
        }
        guard architecture.vocabularySize > 0 else {
            throw EngineError.unsupportedArchitecture(
                feature: "an empty vocabulary",
                detail:
                    "the checkpoint states \(architecture.vocabularySize) tokens, so no logit row "
                    + "can be sampled from")
        }

        try Self.refuseScalarFeatures(
            metadata: metadata, key: key, family: family.lowercased(), architecture: architecture,
            weightsCarry: weights.contains, allowLayerVariation: allowLayerVariation)
        try Self.refuseTensorFeatures(in: weights, family: family.lowercased())
        try Self.refuseUndiscoverableBias(in: weights)
        try Self.refuseUnnormalisedBlocks(in: weights)

        let localFlags =
            LayerRotaryFrequencies.localLayers(
                metadata: metadata, key: key, layerCount: architecture.layerCount) ?? []
        let sharedCount =
            allowLayerVariation
            ? (metadata.first(of: [key("attention.shared_kv_layers"), "num_kv_shared_layers"])?
                .intValue ?? 0) : 0
        let ownerCount = Swift.max(0, architecture.layerCount - sharedCount)
        var kvSources = [Int?](repeating: nil, count: architecture.layerCount)
        if sharedCount > 0, ownerCount >= 2 {
            for layer in ownerCount ..< architecture.layerCount {
                let isLocal = layer < localFlags.count && localFlags[layer]
                kvSources[layer] = ownerCount - (isLocal ? 2 : 1)
            }
        }
        // Last: a checkpoint with a named shape is refused by that name, not by an incidental missing tensor.
        try Self.refuseUnresolvableTensors(in: weights, sharedKVSourceLayer: kvSources)

        let resolved: RotaryScaling
        if let scaling {
            resolved = scaling
        } else {
            resolved = try RotaryScaling(metadata: metadata, family: family)
        }
        // Over the rotated slice only: a partial rotation spaces its frequencies across the slice, not the head.
        var frequencies = resolved.inverseFrequencies(
            headDimension: architecture.ropeDimension, theta: architecture.ropeTheta)
        try Self.applyPrecomputedMultipliers(from: weights, to: &frequencies)

        self.scaling = resolved
        self.inverseFrequencies = frequencies
        self.rotary = try LayerRotaryFrequencies(
            frequencies: frequencies, metadata: metadata, key: key, architecture: architecture,
            scaling: resolved)
        self.attentionScale = resolved.attentionScale
        self.embeddingScale =
            family.lowercased().hasPrefix("gemma")
            ? Float(architecture.embeddingDimension).squareRoot() : 1
        self.logitScale = try Self.resolveLogitScale(metadata: metadata, key: key)
        self.finalLogitSoftcap =
            metadata.first(of: [key("final_logit_softcapping"), "final_logit_softcapping"])?
            .floatValue
        self.attentionLogitSoftcap =
            metadata.first(of: [key("attn_logit_softcapping"), "attn_logit_softcapping"])?
            .floatValue
        self.slidingWindow = Self.resolveSlidingWindow(
            metadata: metadata, key: key, contextLength: architecture.contextLength)
        self.localWindowLayers = localFlags
        self.sharedKVSourceLayer = kvSources
        self.kvOwnerLayerCount = sharedCount > 0 ? ownerCount : architecture.attentionLayerCount()
        let lowerFamily = family.lowercased()
        self.usesGemma4Attention =
            lowerFamily == "gemma4" || lowerFamily == "gemma4-assistant"
            || lowerFamily == "gemma4_text" || lowerFamily == "gemma4_moe"
        self.perLayerEmbedding =
            allowLayerVariation ? try PerLayerEmbeddingConfig.resolve(in: weights) : nil
        self.layerGeometries = try Self.resolveLayerGeometries(for: architecture)
    }

    private static func resolveLayerGeometries(
        for architecture: ArchitectureMetadata
    ) throws(EngineError) -> [AttentionLayerGeometry?] {
        var geoms: [AttentionLayerGeometry?] = []
        geoms.reserveCapacity(architecture.layerCount)
        for layer in 0 ..< architecture.layerCount {
            geoms.append(try architecture.attentionGeometry(atLayer: layer))
        }
        return geoms
    }

    private static func resolveLogitScale(
        metadata: ModelMetadata, key: (String) -> String
    ) throws(EngineError) -> Float {
        guard let raw = metadata.first(of: [key("logit_scale"), "logit_scale"])?.floatValue else { return 1 }
        guard raw.isFinite, raw > 0 else {
            throw EngineError.malformedField("\(key("logit_scale")) = \(raw) must be finite and positive")
        }
        return raw
    }

    private static func resolveSlidingWindow(
        metadata: ModelMetadata, key: (String) -> String, contextLength: Int
    ) -> Int? {
        guard let rawWin = metadata.first(of: [key("attention.sliding_window"), "sliding_window"])?.intValue,
            rawWin > 0, rawWin < contextLength,
            metadata.first(of: ["use_sliding_window"])?.boolValue != false
        else { return nil }
        return rawWin
    }

    private static func applyPrecomputedMultipliers(
        from weights: ModelWeights, to frequencies: inout [Float]
    ) throws(EngineError) {
        let candidates = ["rope_freqs.weight", "rope.freqs", "model.rotary_emb.inv_freq"]
        guard let name = candidates.first(where: weights.contains) else { return }
        let view = try weights.view(of: name)
        var buffer = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &buffer)
        let multipliers = try buffer.toFloat32Array()
        guard multipliers.count == frequencies.count else {
            throw EngineError.shapeMismatch(
                expected: [frequencies.count], actual: [multipliers.count])
        }
        // Divided, not multiplied — pinned against the closed form by RotaryScalingTests; a flipped reciprocal here is silent, not a crash.
        for pair in 0 ..< frequencies.count where multipliers[pair] > 0 {
            frequencies[pair] /= multipliers[pair]
        }
    }
}
