import BasaltCore

/// What llama.cpp does with one `general.architecture` string, for the two terms
/// GGUF does not state and a runtime cannot derive.
///
/// **Why this is a table and not a rule.** A GGUF header states every number a
/// block needs and none of the *conventions* the block runs under. The rotary
/// pairing is a property of the converter, not of the file; the feed-forward
/// non-linearity is a property of the original architecture and appears nowhere.
/// Both therefore have to be looked up by family, and both are the kind of term
/// that is fluent-and-wrong when it is looked up incorrectly — no shape check,
/// no magnitude check and no finiteness check can see either of them.
///
/// **The two lists are transcribed, not reasoned about.** They are
/// `llama_model_rope_type` in `src/llama-model.cpp` at llama.cpp `c060ca9`,
/// joined to `LLM_ARCH_NAMES` in `src/llama-arch.cpp` for the spelling, and they
/// were extracted mechanically rather than read across and retyped: a hand-copy
/// is the exact step at which a transposition gets introduced, and a
/// transposition here is as invisible as the "interleaved, always" that
/// preceded it.
///
/// **What is deliberately not a default.** A family in none of these lists is
/// ``Rotation/undecided`` and is refused. The previous answer — fall through to
/// interleaved — was an inference, and it was wrong for every Gemma, Qwen, Phi,
/// Falcon and StableLM checkpoint this loader had ever read. Twenty families in
/// llama.cpp's NEOX list are absent from the set this file replaced and would
/// have inherited that same inference. Refusing is the only answer that does not
/// quietly ship the next one.
enum GGUFFamily {
    /// Which two elements of a head llama.cpp turns together.
    enum Rotation: Sendable, Hashable {
        /// `(2i, 2i+1)` — llama.cpp's `LLAMA_ROPE_TYPE_NORM`.
        case interleaved
        /// `(i, i + d/2)` — llama.cpp's `LLAMA_ROPE_TYPE_NEOX`.
        case halved
        /// `LLAMA_ROPE_TYPE_MROPE` or `_IMROPE`: the position is split into
        /// sections and each rotates a different slice of the head. Not a
        /// pairing this runtime can express by choosing one of the two above.
        case sectioned
        /// `LLAMA_ROPE_TYPE_NONE`: the family carries position some other way —
        /// learned embeddings, ALiBi, or a recurrent state. Rotating it at all
        /// is the error.
        case absent
        /// In none of llama.cpp's lists at the pinned commit. Not a pairing, an
        /// admission.
        case undecided
    }

    /// The rotation llama.cpp applies to `family`.
    ///
    /// - Parameters:
    ///   - family: the `general.architecture` string, exactly as
    ///     `llama-arch.cpp` spells it.
    ///   - declaresRotarySections: whether the header carries
    ///     `<family>.rope.dimension_sections`. Three families branch on it —
    ///     llama.cpp asks `hparams.use_mrope()` — so the family name alone does
    ///     not decide them.
    /// - Complexity: O(1).
    static func rotation(of family: String, declaresRotarySections: Bool = false) -> Rotation {
        if let branch = sectionBranchingFamilies[family] {
            return declaresRotarySections ? .sectioned : branch
        }
        if interleavedFamilies.contains(family) { return .interleaved }
        if halvedFamilies.contains(family) { return .halved }
        if sectionedFamilies.contains(family) { return .sectioned }
        if unrotatedFamilies.contains(family) { return .absent }
        return .undecided
    }

    /// `LLAMA_ROPE_TYPE_NORM`, the layout `convert_hf_to_gguf.py` permutes the
    /// query and key weights into.
    static let interleavedFamilies: Set<String> = [
        "arcee", "arctic", "baichuan", "bailingmoe", "bailingmoe3", "chameleon", "chatglm",
        "cohere2", "cohere2moe", "command-r", "deci", "deepseek", "deepseek2", "deepseek2-ocr",
        "deepseek32", "deepseek4", "dots3note", "eagle3", "ernie4_5", "ernie4_5-moe", "glm-dsa",
        "granite", "granite_swa", "granitehybrid", "granitemoe", "graniteswitch", "internlm2",
        "llada", "llama", "llama-embed", "llama4", "maincoder", "minicpm", "mistral3", "mistral4",
        "muse-glimmer", "nanbeige", "neo-bert", "olmo", "plm", "pockettts", "smollm3", "starcoder",
        "xverse",
    ]

    /// `LLAMA_ROPE_TYPE_NEOX`, the Hugging Face layout the converter leaves
    /// alone.
    static let halvedFamilies: Set<String> = [
        "afmoe", "apertus", "bailingmoe2", "bert", "bitnet", "codeshell", "cogvlm", "dbrx", "dots1",
        "dream", "eurobert", "exaone", "exaone-moe", "exaone4", "falcon", "falcon-h1", "gemma",
        "gemma-embedding", "gemma2", "gemma3", "gemma3n", "gemma4", "gemma4-assistant", "gpt-oss",
        "gptneox", "grok", "grovemoe", "hunyuan-dense", "hunyuan-moe", "hy_v3", "jais2",
        "jina-bert-v3", "laguna", "lfm2", "lfm2moe", "llada-moe", "mellum", "mimo2", "minicpm3",
        "minimax-01", "minimax-m2", "minimax-m3", "modern-bert", "nemotron", "nomic-bert",
        "nomic-bert-moe", "olmo2", "olmoe", "openelm", "orion", "pangu-embedded", "phi2", "phi3",
        "phimoe", "plamo", "plamo2", "plamo3", "qwen", "qwen2", "qwen2moe", "qwen3", "qwen3moe",
        "qwen3next", "rnd1", "seed_oss", "smallthinker", "stablelm", "starcoder2", "step35",
        "talkie",
    ]

    /// `LLAMA_ROPE_TYPE_MROPE` and `_IMROPE`.
    static let sectionedFamilies: Set<String> = [
        "paddleocr", "qwen2vl", "qwen35", "qwen35moe", "qwen3tts", "qwen3vl", "qwen3vlmoe",
    ]

    /// `LLAMA_ROPE_TYPE_NONE`.
    static let unrotatedFamilies: Set<String> = [
        "arwkv7", "bloom", "gpt2", "gptj", "jais", "jamba", "jina-bert-v2", "kimi-k3",
        "kimi-linear", "mamba", "mamba2", "mpt", "nemotron_h", "nemotron_h_moe", "refact", "rwkv6",
        "rwkv6qwen2", "rwkv7", "t5", "t5encoder", "wavtokenizer-dec",
    ]

    /// The families llama.cpp decides with `use_mrope()`, mapped to what they
    /// are when the header declares no sections.
    ///
    /// `dflash` is deliberately absent: it branches on `dsv4_hc_mult`, a
    /// hyperparameter this runtime does not read, so it is ``Rotation/undecided``
    /// rather than guessed either way.
    static let sectionBranchingFamilies: [String: Rotation] = [
        "glm4": .interleaved, "glm4moe": .halved, "hunyuan_vl": .halved,
    ]

    // MARK: - The feed-forward non-linearity

    /// What llama.cpp runs in the feed-forward, or `nil` for a form this runtime
    /// has no case for.
    ///
    /// **A correction list over a gated-SiLU default, and the default is an
    /// inference.** It is a weaker inference than the rotary one — a decoder
    /// shipped after 2023 is overwhelmingly likely to be SwiGLU — but it is the
    /// same *kind* of inference, and it fails the same way: SiLU and GELU differ
    /// by at most about 0.05 over the range activations actually occupy, so a
    /// checkpoint run with the wrong one produces text that is fluent, plausible
    /// and not what the weights mean.
    ///
    /// **Why GELU here is the tanh approximation and not the exact form.**
    /// llama.cpp's `LLM_FFN_GELU` lowers to `ggml_gelu`, which is
    /// `0.5x(1 + tanh(sqrt(2/pi)(x + 0.044715x^3)))` — the approximation, not
    /// `erf`. Gemma is the one family in this table whose activation has been
    /// checked against llama.cpp token for token, it is `LLM_FFN_GELU`, and
    /// ``ActivationFunction/geluTanh`` is what reproduced it. Every other
    /// `LLM_FFN_GELU` family is therefore spelled the same way, because the
    /// alternative is to spell the verified case one way and its identical
    /// neighbours another. Note that this follows llama.cpp rather than the
    /// checkpoint's own `hidden_act`, which for GPT-NeoX says exact `erf`: the
    /// oracle this package is measured against is llama.cpp's output.
    ///
    /// - Complexity: O(1).
    static func activation(of family: String) -> ActivationFunction? {
        if unexpressibleActivations.contains(family) { return nil }
        return tanhGeluFamilies.contains(family) ? .geluTanh : .silu
    }

    /// Every family llama.cpp runs through `ggml_gelu`, gated or not.
    ///
    /// `bloom`, `gpt2` and `mpt` are GELU too and are deliberately absent: their
    /// rotation is ``Rotation/absent``, so they are refused before an activation
    /// is ever asked for, and listing them here would advertise support that
    /// cannot be reached — which is how `openai-moe` sat in the rotary list for
    /// the life of the project under a name no converter writes.
    static let tanhGeluFamilies: Set<String> = [
        "bert", "codeshell", "falcon", "gemma", "gemma-embedding", "gemma2", "gemma3", "gemma3n",
        "gemma4", "gemma4-assistant", "gptneox", "grok", "modern-bert", "phi2", "starcoder",
        "starcoder2",
    ]

    /// Families whose feed-forward this runtime cannot express at all.
    ///
    /// `arcee`, `jais2` and `nemotron` use a squared ReLU; `gpt-oss` uses
    /// llama.cpp's `SWIGLU_OAI`, a clamped SwiGLU with a learned alpha. None of
    /// the three cases in ``ActivationFunction`` is any of those, and running
    /// the nearest one is a different model. `arcee` is the one that matters
    /// today: it is in llama.cpp's interleaved list, so nothing else about it
    /// would have been refused, and it would have run as a SwiGLU llama.
    static let unexpressibleActivations: Set<String> = ["arcee", "gpt-oss", "jais2", "nemotron"]
}
