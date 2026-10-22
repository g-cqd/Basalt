import BasaltCore

/// GGUF namespaces every hyperparameter under the model family (e.g. `llama.block_count` vs `gemma3.block_count`); every lookup below is built from `general.architecture` at runtime.
enum GGUFArchitecture {
    static func metadata(from metadata: ModelMetadata) throws(EngineError) -> ArchitectureMetadata {
        let family = try metadata.requireString(["general.architecture"])
        func key(_ suffix: String) -> String { "\(family).\(suffix)" }

        let layerCount = try metadata.requireInt([key("block_count")])
        let embedding = try metadata.requireInt([key("embedding_length")])
        let heads = try metadata.requireInt([key("attention.head_count")])
        // Multi-head attention is the default when the key is absent — grouped-query attention was the later innovation, so files predating it omit it.
        let kvHeads = metadata.int([key("attention.head_count_kv")], default: heads)
        // Stated independently by Gemma; derived elsewhere.
        let headDimension = metadata.int(
            [key("attention.key_length")], default: heads > 0 ? embedding / heads : 0)
        let feedForward = metadata.int([key("feed_forward_length")], default: 4 * embedding)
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

        return ArchitectureMetadata(
            architecture: family,
            layerCount: layerCount,
            embeddingDimension: embedding,
            feedForwardDimension: feedForward,
            headCount: heads,
            keyValueHeadCount: kvHeads,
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
            sparsity: sparsity(from: metadata, key: key))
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
}
