import BasaltCore

enum GGUFFamily {
    enum Rotation: Sendable, Hashable {
        /// `(2i, 2i+1)` — llama.cpp's `LLAMA_ROPE_TYPE_NORM`.
        case interleaved
        /// `(i, i + d/2)` — llama.cpp's `LLAMA_ROPE_TYPE_NEOX`.
        case halved
        case sectioned
        case absent
        case undecided
    }

    static func rotation(of family: String, declaresRotarySections: Bool = false) -> Rotation {
        // Qwen3.5 splits the position into sections, one per axis of an image or video. Text has one axis, so
        // every section carries the same position and the rotation is plain NeoX over the rotated slice.
        if textOnlySectionedFamilies.contains(family) { return .halved }
        if let branch = sectionBranchingFamilies[family] {
            return declaresRotarySections ? .sectioned : branch
        }
        if interleavedFamilies.contains(family) { return .interleaved }
        if halvedFamilies.contains(family) { return .halved }
        if sectionedFamilies.contains(family) { return .sectioned }
        if unrotatedFamilies.contains(family) { return .absent }
        return .undecided
    }

    /// `LLAMA_ROPE_TYPE_NORM` — the layout `convert_hf_to_gguf.py` permutes query/key weights into.
    static let interleavedFamilies: Set<String> = [
        "arcee", "arctic", "baichuan", "bailingmoe", "bailingmoe3", "chameleon", "chatglm",
        "cohere2", "cohere2moe", "command-r", "deci", "deepseek", "deepseek2", "deepseek2-ocr",
        "deepseek32", "deepseek4", "dots3note", "eagle3", "ernie4_5", "ernie4_5-moe", "glm-dsa",
        "granite", "granite_swa", "granitehybrid", "granitemoe", "graniteswitch", "internlm2",
        "llada", "llama", "llama-embed", "llama4", "maincoder", "minicpm", "mistral3", "mistral4",
        "muse-glimmer", "nanbeige", "neo-bert", "olmo", "plm", "pockettts", "smollm3", "starcoder",
        "xverse"
    ]

    /// `LLAMA_ROPE_TYPE_NEOX` — the Hugging Face layout the converter leaves alone.
    static let halvedFamilies: Set<String> = [
        "afmoe", "apertus", "bailingmoe2", "bert", "bitnet", "codeshell", "cogvlm", "dbrx", "dots1",
        "dream", "eurobert", "exaone", "exaone-moe", "exaone4", "falcon", "falcon-h1", "gemma",
        "gemma-embedding", "gemma2", "gemma3", "gemma3n", "gemma4", "gemma4-assistant", "gpt-oss",
        "gptneox", "grok", "grovemoe", "hunyuan-dense", "hunyuan-moe", "hy_v3", "inkling2_loop",
        "jais2",
        "jina-bert-v3", "laguna", "lfm2", "lfm2moe", "llada-moe", "mellum", "mimo2", "minicpm3",
        "minimax-01", "minimax-m2", "minimax-m3", "modern-bert", "nemotron", "nomic-bert",
        "nomic-bert-moe", "olmo2", "olmoe", "openelm", "orion", "pangu-embedded", "phi2", "phi3",
        "phimoe", "plamo", "plamo2", "plamo3", "qwen", "qwen2", "qwen2moe", "qwen3", "qwen3moe",
        "qwen3next", "rnd1", "seed_oss", "smallthinker", "stablelm", "starcoder2", "step35",
        "talkie"
    ]

    static let sectionedFamilies: Set<String> = [
        "paddleocr", "qwen2vl", "qwen3tts", "qwen3vl", "qwen3vlmoe"
    ]

    /// Sectioned families this runtime runs, because its one position per token is every section's position.
    /// The text path of such a model is exactly what this engine computes; an image or a video is not, and has
    /// no way in.
    static let textOnlySectionedFamilies: Set<String> = ["qwen35", "qwen35moe", "qwen4exp", "dflash"]

    /// Blocks whose query projection is twice as wide, the second half gating the attention output.
    static let gatedAttentionFamilies: Set<String> = ["qwen35", "qwen35moe", "qwen4exp"]

    static let unrotatedFamilies: Set<String> = [
        "arwkv7", "bloom", "gpt2", "gptj", "jais", "jamba", "jina-bert-v2", "kimi-k3",
        "kimi-linear", "mamba", "mamba2", "mpt", "nemotron_h", "nemotron_h_moe", "refact", "rwkv6",
        "rwkv6qwen2", "rwkv7", "t5", "t5encoder", "wavtokenizer-dec"
    ]

    /// `dflash` is deliberately absent (branches on unread hyperparameter `dsv4_hc_mult`) — left `.undecided` rather than guessed either way.
    static let sectionBranchingFamilies: [String: Rotation] = [
        "glm4": .interleaved, "glm4moe": .halved, "hunyuan_vl": .halved
    ]

    static func activation(of family: String) -> ActivationFunction? {
        if unexpressibleActivations.contains(family) { return nil }
        return tanhGeluFamilies.contains(family) ? .geluTanh : .silu
    }

    static let tanhGeluFamilies: Set<String> = [
        "bert", "codeshell", "falcon", "gemma", "gemma-embedding", "gemma2", "gemma3", "gemma3n",
        "gemma4", "gemma4-assistant", "gptneox", "grok", "modern-bert", "phi2", "starcoder",
        "starcoder2"
    ]

    /// Feed-forwards this runtime cannot express (squared ReLU: arcee/jais2/nemotron; clamped SwiGLU: gpt-oss) — refused rather than run as the nearest approximation.
    static let unexpressibleActivations: Set<String> = ["arcee", "gpt-oss", "jais2", "nemotron"]
}
