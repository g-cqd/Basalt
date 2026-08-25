import BasaltCore

/// Turns GGUF's architecture-prefixed key names into ``ArchitectureMetadata``.
///
/// GGUF namespaces every hyperparameter under the model family — a Llama file
/// says `llama.block_count` and a Gemma file says `gemma3.block_count` — so
/// every lookup is built from `general.architecture` at run time. That is the
/// whole trick, and it is why this file has no per-architecture branches for
/// the numbers themselves.
enum GGUFArchitecture {
    /// Extracts the shape of the model.
    ///
    /// - Throws: ``EngineError/missingMetadata(key:)`` for a key the runtime
    ///   cannot proceed without. Deliberately strict: a model whose head count
    ///   is guessed produces attention that is confidently wrong, and there is
    ///   no downstream check that would notice.
    static func metadata(from metadata: ModelMetadata) throws(EngineError) -> ArchitectureMetadata {
        let family = try metadata.requireString(["general.architecture"])
        func key(_ suffix: String) -> String { "\(family).\(suffix)" }

        let layerCount = try metadata.requireInt([key("block_count")])
        let embedding = try metadata.requireInt([key("embedding_length")])
        let heads = try metadata.requireInt([key("attention.head_count")])
        // Multi-head attention is the default when a file does not say, because
        // grouped-query attention was the innovation and files predating it
        // omit the key.
        let kvHeads = metadata.int([key("attention.head_count_kv")], default: heads)
        // Stated independently by Gemma; derived elsewhere.
        let headDimension = metadata.int(
            [key("attention.key_length")], default: heads > 0 ? embedding / heads : 0)
        let feedForward = metadata.int([key("feed_forward_length")], default: 4 * embedding)
        let contextLength = metadata.int([key("context_length")], default: 4096)
        let normEpsilon = metadata.float(
            [
                key("attention.layer_norm_rms_epsilon"),
                key("attention.layer_norm_epsilon"),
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
            ropePairing: pairing(for: family),
            activation: activation(for: family),
            // llama.cpp emits no `output.weight` when the model ties them, so
            // the tensor's absence is the signal. The metadata key exists in
            // some converters and is preferred when present.
            tiesWordEmbeddings: metadata[key("tie_word_embeddings")]?.boolValue ?? false,
            sparsity: sparsity(from: metadata, key: key))
    }

    /// Whatever the file says about how much of itself runs per token.
    ///
    /// GGUF expresses mixture-of-experts routing and nothing else. It has keys
    /// for the number of experts, the number used, and their feed-forward
    /// width, and a `blk.N.ffn_gate_inp.weight` router tensor per layer.
    ///
    /// It has **no** vocabulary for nested or per-layer-embedding models — the
    /// Gemma "E4B" shape, where a 12B checkpoint activates roughly 4B per token
    /// by slicing each tensor rather than by selecting whole experts. A GGUF
    /// conversion of such a model is flattened to whichever submodel was
    /// chosen at conversion time, so the *file* is dense even though the
    /// original is not. This returns `nil` in that case, which is honest: the
    /// engine knows it does not know, rather than recording a fraction it
    /// cannot support.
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

    /// The feed-forward non-linearity, which GGUF does not state.
    ///
    /// Every architecture this engine reads uses SiLU with a gate; GeLU
    /// belongs to the GPT-2 lineage and to Gemma's older releases. Keyed by
    /// family rather than assumed, so adding a GeLU model is a line here rather
    /// than a debugging session.
    private static func activation(for family: String) -> ActivationFunction {
        switch family {
        case "gpt2", "gptneox", "starcoder", "bloom": .gelu
        case "gemma", "gemma2", "gemma3", "gemma3n", "gemma4", "gemma-embedding": .geluTanh
        default: .silu
        }
    }

    /// Which elements of a head the rotation pairs, which GGUF also does not
    /// state.
    ///
    /// **This file used to answer "interleaved, always", and that was wrong for
    /// every Gemma, Qwen, Phi, Falcon and StableLM checkpoint it had ever
    /// read.** The pairing is a property of the *converter*, and llama.cpp's
    /// converter does not normalise it: `convert_hf_to_gguf.py` permutes the
    /// query and key weights into the interleaved layout for the llama lineage
    /// and leaves the Hugging Face halved layout alone for the rest, so
    /// `llama_model_rope_type` has two lists and every architecture is in one of
    /// them. The families below are its `LLAMA_ROPE_TYPE_NEOX` list, spelled
    /// with the `general.architecture` strings `llama-arch.cpp` gives them.
    ///
    /// **How the old answer hid.** Rotating `(2i, 2i+1)` where the checkpoint
    /// means `(i, i + d/2)` is the identity at position zero and a rounding
    /// error at position one — both pairings agree to first order in the angle —
    /// so a short prompt comes out right and a long one drifts. Measured on a
    /// real `gemma-2b-it`: identical to llama.cpp's logits at two positions,
    /// visibly reordered at five, and a different token at six. Nothing about
    /// that reads as an error; it reads as a model with a poor sense of word
    /// order.
    ///
    /// A family in neither of llama.cpp's lists gets the interleaved layout,
    /// which is what this file has always assumed and is the one inference left
    /// here. It is an inference: a family that arrives tomorrow and belongs in
    /// the other list will be fluent and wrong, exactly as Gemma was.
    ///
    /// - Complexity: O(1).
    private static func pairing(for family: String) -> RotaryPairing {
        halvedFamilies.contains(family) ? .halved : .interleaved
    }

    /// llama.cpp's `LLAMA_ROPE_TYPE_NEOX` architectures, by GGUF name.
    private static let halvedFamilies: Set<String> = [
        "falcon", "falcon-h1", "grok", "dbrx", "bert", "nomic-bert", "nomic-bert-moe",
        "jina-bert-v3", "modern-bert", "eurobert", "neo-bert",
        "stablelm", "bitnet", "jais2",
        "qwen", "qwen2", "qwen2moe", "qwen2vl", "qwen3", "qwen3moe", "qwen3next", "qwen3vl",
        "qwen3vlmoe", "qwen35", "qwen35moe", "dream", "llada-moe", "rnd1",
        "olmo2", "olmoe", "phi2", "phi3", "phimoe", "plamo", "plamo2", "plamo3",
        "gemma", "gemma2", "gemma3", "gemma3n", "gemma4", "gemma4-assistant", "gemma-embedding",
        "starcoder2", "openelm", "gptneox", "codeshell", "orion", "nemotron",
        "exaone", "exaone4", "exaone-moe", "minicpm3", "bailingmoe2", "dots1", "hunyuan-moe",
        "openai-moe", "glm4", "glm4moe",
    ]
}
