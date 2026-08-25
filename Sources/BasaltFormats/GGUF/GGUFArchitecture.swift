import BasaltCore

/// Turns GGUF's architecture-prefixed key names into ``ArchitectureMetadata``.
///
/// GGUF namespaces every hyperparameter under the model family — a Llama file
/// says `llama.block_count` and a Gemma file says `gemma3.block_count` — so
/// every lookup is built from `general.architecture` at run time. That is the
/// whole trick, and it is why this file has no per-architecture branches for
/// the numbers themselves.
///
/// The *conventions* are the exception, and they are the reason ``GGUFFamily``
/// exists. Two terms a block needs appear nowhere in a GGUF header at all —
/// which two elements of a head the rotation pairs, and which non-linearity the
/// feed-forward runs — so both have to be looked up by family, and both are
/// invisible when the lookup is wrong.
enum GGUFArchitecture {
    /// Extracts the shape of the model.
    ///
    /// - Throws: ``EngineError/missingMetadata(key:)`` for a key the runtime
    ///   cannot proceed without, or
    ///   ``EngineError/unsupportedArchitecture(feature:detail:)`` for a family
    ///   whose rotary pairing or feed-forward this runtime cannot decide or
    ///   cannot express. Deliberately strict in both cases and for one reason:
    ///   a model whose head count is guessed produces attention that is
    ///   confidently wrong, a model whose rotary pairing is guessed produces
    ///   text that is confidently wrong, and there is no downstream check that
    ///   would notice either.
    /// - Complexity: O(1) in the number of keys read, plus O(*vocabulary*) if
    ///   the file states its token list and not its size.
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
            ropePairing: try pairing(
                for: family,
                declaresRotarySections: metadata[key("rope.dimension_sections")] != nil),
            activation: try activation(for: family),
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
    /// Delegated to ``GGUFFamily/activation(of:)`` so that adding an
    /// architecture means deciding this term and the rotary pairing in the same
    /// place, rather than deciding one and inheriting the other.
    ///
    /// - Throws: ``EngineError/unsupportedArchitecture(feature:detail:)`` for a
    ///   family whose feed-forward is none of the three forms this runtime
    ///   computes. Refused rather than approximated: a squared ReLU run as a
    ///   gated SiLU is a checkpoint that loads, runs and means something else.
    /// - Complexity: O(1).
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
    /// them. Both lists live in ``GGUFFamily``.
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
    /// **The fall-through is gone.** It used to be interleaved, which is what
    /// this file had always assumed, and it was the one inference left here.
    /// Twenty families in llama.cpp's halved list were missing from the set that
    /// replaced the original mistake and would have inherited that inference
    /// silently — so a family this loader has not been taught is now a refusal
    /// rather than a guess.
    ///
    /// - Throws: ``EngineError/unsupportedArchitecture(feature:detail:)`` for a
    ///   family whose rotation is undecided, sectioned, or absent.
    /// - Complexity: O(1).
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
