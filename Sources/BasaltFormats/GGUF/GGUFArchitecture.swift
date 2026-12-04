import BasaltCore

/// GGUF namespaces every hyperparameter under the model family (e.g. `llama.block_count` vs `gemma3.block_count`); every lookup below is built from `general.architecture` at runtime.
enum GGUFArchitecture {
    static func metadata(from metadata: ModelMetadata) throws(EngineError) -> ArchitectureMetadata {
        let family = try metadata.requireString(["general.architecture"])
        if family == "clip" {
            return try clipProjectorMetadata(from: metadata)
        }
        func key(_ suffix: String) -> String { "\(family).\(suffix)" }

        // Qwen3.5 stores its multi-token-prediction block after the trunk, in the same numbering. It is a draft
        // head, not part of the model's forward pass, and counting it would make a 32-block model 33.
        let nextnBlocks = try GGUFIntegerField.scalar(metadata, key: key("nextn_predict_layers"), fallback: 0)
        let totalBlocks = try metadata.requireInt([key("block_count")])
        guard totalBlocks >= 0, nextnBlocks >= 0, nextnBlocks <= totalBlocks else {
            throw EngineError.invalidShape(dimensions: [totalBlocks, nextnBlocks])
        }
        let layerCount = totalBlocks - nextnBlocks
        let blocks = (total: totalBlocks, trunk: layerCount)
        let embedding = try metadata.requireInt([key("embedding_length")])
        let heads = try metadata.requireInt([key("attention.head_count")])
        // Multi-head attention is the default when the key is absent — grouped-query attention was the later innovation, so files predating it omit it.
        let kv = try GGUFIntegerField.read(
            metadata, key: key("attention.head_count_kv"), fallback: heads, blocks: blocks)
        // Stated independently by Gemma; derived elsewhere.
        let headDimension = try GGUFIntegerField.scalar(
            metadata, key: key("attention.key_length"), fallback: heads > 0 ? embedding / heads : 0)
        let rotary = try GGUFIntegerField.scalar(metadata, key: key("rope.dimension_count"), fallback: headDimension)
        let feedForward = try GGUFIntegerField.feedForward(
            metadata, key: key("feed_forward_length"), embedding: embedding, blocks: blocks,
            allowPerLayer: family == "gemma4" || family == "gemma4-assistant")
        let contextLength = metadata.int([key("context_length")], default: 4096)
        let normEpsilon = metadata.float(
            [
                key("attention.layer_norm_rms_epsilon"),
                key("attention.layer_norm_epsilon")
            ], default: 1e-5)
        let ropeTheta = metadata.float([key("rope.freq_base")], default: 10000)
        let vocabulary =
            metadata["tokenizer.ggml.tokens"]?.arrayValue?.count
            ?? metadata.int([key("vocab_size")], default: 0)
        try refuseBidirectionalAttention(metadata, key: key, family: family)
        try validateTextOnlySections(metadata, key: key, family: family)

        return ArchitectureMetadata(
            architecture: family,
            layerCount: layerCount,
            embeddingDimension: embedding,
            feedForwardDimension: feedForward.first,
            headCount: heads,
            keyValueHeadCount: kv.first,
            headDimension: headDimension,
            vocabularySize: vocabulary,
            contextLength: contextLength,
            normEpsilon: normEpsilon,
            ropeTheta: ropeTheta,
            ropePairing: try pairing(
                for: family,
                declaresRotarySections: metadata[key("rope.dimension_sections")] != nil),
            activation: try activation(for: family),
            // llama.cpp emits no `output.weight` when the model ties embeddings, so the tensor's absence is the signal; the metadata key is preferred when present.
            tiesWordEmbeddings: metadata[key("tie_word_embeddings")]?.boolValue ?? false,
            sparsity: sparsity(from: metadata, key: key),
            ropeDimension: rotary,
            attentionOutputGate: GGUFFamily.gatedAttentionFamilies.contains(family),
            hybrid: try hybridLayout(from: metadata, key: key, layerCount: layerCount),
            layerAttention: try layerAttention(
                metadata: metadata, family: family, blocks: blocks, heads: heads, kv: kv,
                dimensions: (key: headDimension, rotary: rotary)),
            layerFeedForwardDimensions: feedForward.perLayer)
    }

    /// Absent for a model with no state-space or linear-attention keys, which is every family but Qwen3.5.
    private static func hybridLayout(
        from metadata: ModelMetadata, key: (String) -> String, layerCount: Int
    ) throws(EngineError) -> HybridLayout? {
        guard let convolution = metadata[key("ssm.conv_kernel")]?.intValue else { return nil }
        let keyDimension = try metadata.requireInt([key("ssm.state_size")])
        let keyHeads = try metadata.requireInt([key("ssm.group_count")])
        let valueHeads = try metadata.requireInt([key("ssm.time_step_rank")])
        let inner = try metadata.requireInt([key("ssm.inner_size")])
        guard valueHeads > 0, inner % valueHeads == 0 else {
            throw EngineError.invalidShape(dimensions: [inner, valueHeads])
        }
        let geometry = try LinearAttentionGeometry(
            convolutionWidth: convolution, keyHeadCount: keyHeads, valueHeadCount: valueHeads,
            keyHeadDimension: keyDimension, valueHeadDimension: inner / valueHeads,
            // The converter permutes the value-side weights so a plain tiling is right.
            valueHeadOrder: .tiled)
        // Stated per block when the converter wrote it; otherwise every `interval`-th block attends.
        let flags: [Bool]
        if let stated = metadata[key("attention.recurrent_layers")]?.arrayValue {
            let all = stated.compactMap(\.boolValue)
            guard all.count == stated.count, all.count >= layerCount else {
                throw EngineError.malformedField(
                    "\(key("attention.recurrent_layers")) lists \(stated.count) flags for "
                        + "\(layerCount) blocks")
            }
            flags = Array(all.prefix(layerCount))
        } else {
            let interval = metadata.int([key("full_attention_interval")], default: 4)
            guard interval > 0 else { throw EngineError.invalidShape(dimensions: [interval]) }
            flags = (0 ..< layerCount).map { ($0 + 1) % interval != 0 }
        }
        return HybridLayout(linearAttention: geometry, isLinear: flags)
    }

    /// Run as plain causal attention, a model that attends in both directions is a different model.
    private static func refuseBidirectionalAttention(
        _ metadata: ModelMetadata, key: (String) -> String, family: String
    ) throws(EngineError) {
        guard metadata[key("attention.causal")]?.boolValue == false else { return }
        throw EngineError.unsupportedArchitecture(
            feature: "bidirectional attention",
            detail:
                "\(key("attention.causal")) is false, so every position attends over every "
                + "other, later ones included. This runtime masks the future, and a model "
                + "trained to read it is not one that a causal mask runs")
    }

    /// The position is shared across sections only while no section is left for the axis text does not have.
    private static func validateTextOnlySections(
        _ metadata: ModelMetadata, key: (String) -> String, family: String
    ) throws(EngineError) {
        guard GGUFFamily.textOnlySectionedFamilies.contains(family),
            let sections = metadata[key("rope.dimension_sections")]?.intArrayValue
        else { return }
        guard sections.count == 4, sections[3] == 0 else {
            throw EngineError.unsupportedArchitecture(
                feature: "sectioned rotary positions",
                detail:
                    "\(key("rope.dimension_sections")) is \(sections): a fourth section rotates "
                    + "by an axis that a text token does not have, so the rotation is not the "
                    + "plain one this runtime computes")
        }
    }

    /// GGUF has no vocabulary for nested/per-layer MoE (e.g. Gemma's "E4B"): such a checkpoint flattens to whichever submodel was converted, so this returns `nil` rather than a fraction it can't support.
    private static func sparsity(
        from metadata: ModelMetadata, key: (String) -> String
    ) -> SparseActivation? {
        let expertCount = metadata[key("expert_count")]?.intValue
        let usedCount = metadata[key("expert_used_count")]?.intValue
        let expertFeedForward = metadata[key("expert_feed_forward_length")]?.intValue
        guard expertCount != nil || usedCount != nil || expertFeedForward != nil else {
            return nil
        }
        return SparseActivation(
            expertCount: expertCount,
            activeExpertCount: usedCount,
            expertFeedForwardDimension: expertFeedForward)
    }

    /// Refused rather than approximated: a squared ReLU run as a gated SiLU is a checkpoint that loads, runs, and means something else.
    private static func activation(for family: String) throws(EngineError) -> ActivationFunction {
        guard let activation = GGUFFamily.activation(of: family) else {
            throw EngineError.unsupportedArchitecture(
                feature: "feed-forward activation",
                detail:
                    "llama.cpp runs \(family) through a non-linearity this runtime has no case "
                    + "for — a squared ReLU, or the clamped SwiGLU gpt-oss uses. Running the "
                    + "nearest of SiLU, GeLU and tanh-GeLU instead is a different model")
        }
        return activation
    }

    private static func pairing(
        for family: String, declaresRotarySections: Bool
    ) throws(EngineError) -> RotaryPairing {
        switch GGUFFamily.rotation(of: family, declaresRotarySections: declaresRotarySections) {
            case .interleaved: return .interleaved
            case .halved: return .halved
            case .sectioned:
                throw EngineError.unsupportedArchitecture(
                    feature: "sectioned rotary positions",
                    detail:
                        "llama.cpp rotates \(family) with m-RoPE: the position is split into "
                        + "sections and each turns a different slice of the head. This runtime "
                        + "carries one position per token and one series per head")
            case .absent:
                throw EngineError.unsupportedArchitecture(
                    feature: "an architecture that is not rotated",
                    detail:
                        "llama.cpp applies no rotation to \(family) — it carries position as a "
                        + "learned embedding, as an attention bias, or in a recurrent state. "
                        + "Rotating it at all is the error")
            case .undecided:
                throw EngineError.unsupportedArchitecture(
                    feature: "rotary pairing",
                    detail:
                        "\(family) is in neither of llama.cpp's rotary lists, so which two elements "
                        + "of a head its converter paired is not known. Both answers load, run and "
                        + "produce fluent text, and only one of them is the checkpoint — so this "
                        + "runtime declines to pick rather than shipping the wrong one quietly")
        }
    }

    /// Parses `general.architecture == "clip"` GGUF multimodal vision projector (`mmproj`) metadata.
    private static func clipProjectorMetadata(
        from metadata: ModelMetadata
    ) throws(EngineError) -> ArchitectureMetadata {
        let layers = try metadata.requireInt(["clip.vision.block_count"])
        let embedding = try metadata.requireInt(["clip.vision.embedding_length"])
        let heads = try metadata.requireInt(["clip.vision.attention.head_count"])
        let ffn = metadata.int(["clip.vision.feed_forward_length"], default: embedding * 4)
        let headDimension = heads > 0 ? embedding / heads : 0
        let normEps = metadata.float(["clip.vision.attention.layer_norm_epsilon"], default: 1e-6)
        let useGelu = metadata["clip.use_gelu"]?.boolValue ?? true
        let useSilu = metadata["clip.use_silu"]?.boolValue ?? false
        let act: ActivationFunction = useSilu ? .silu : (useGelu ? .gelu : .geluTanh)
        let imageSize = metadata.int(["clip.vision.image_size"], default: 384)
        let patchSize = metadata.int(["clip.vision.patch_size"], default: 14)
        let grid = patchSize > 0 ? imageSize / patchSize : 1
        return ArchitectureMetadata(
            architecture: "clip",
            layerCount: layers,
            embeddingDimension: embedding,
            feedForwardDimension: ffn,
            headCount: heads,
            keyValueHeadCount: heads,
            headDimension: headDimension,
            vocabularySize: 0,
            contextLength: Swift.max(1, grid * grid + 1),
            normEpsilon: normEps,
            ropeTheta: 10000,
            ropePairing: .halved,
            activation: act,
            tiesWordEmbeddings: false)
    }
}
