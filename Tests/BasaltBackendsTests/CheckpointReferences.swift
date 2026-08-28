import BasaltCore

/// llama.cpp's greedy answer for one checkpoint, as token identifiers.
///
/// Identifiers rather than text, on both sides, so that nothing about
/// tokenisation is folded into the comparison. That is not pedantry: two of the
/// five checkpoints here cannot be compared as text at all. Basalt's
/// SentencePiece splits TinyLlama's prompt into 892 pieces where llama.cpp
/// splits it into 889, and Basalt's tokeniser refuses an OLMo-2 outright because
/// its header names a pre-tokeniser this package does not implement. Both of
/// those are real gaps and neither is a gap in the *arithmetic* — feeding
/// identifiers is what separates the two questions.
///
/// ### Provenance
/// Every array below was produced by `Benchmarks/Comparison/reference_tokens.py`
/// against llama.cpp `c060ca9` built with Metal, at `--temp 0 --top-k 1 -s 0
/// --ignore-eos`, from the first 260 bytes of `Benchmarks/Comparison/prompt-long.txt`.
/// `prompt` is `llama-tokenize --ids`, which is llama.cpp's own segmentation and
/// is exact. `expected` is llama.cpp's continuation re-tokenised *across the
/// join* — `prompt + completion` as one string, sliced at the prompt's length —
/// and it is checked two ways before it is written: the result must begin with
/// exactly the prompt's identifiers, and it must contain exactly as many
/// identifiers as llama.cpp reports generated tokens. Re-tokenising the
/// completion alone fails both checks on a SentencePiece vocabulary, which is
/// how the join was found to matter: it produced 26 identifiers for TinyLlama's
/// 24 generated tokens and 25 for Gemma's.
enum CheckpointReferences {
    /// One architecture, its declared conventions, and the answer it must give.
    struct Checkpoint: Sendable {
        /// The file under `/tmp/basalt-models`.
        let file: String
        /// `general.architecture`, asserted before a token is generated so that
        /// a failure below is about arithmetic and not about what was read.
        let family: String
        /// Which two elements of a head rotate together. The term this whole
        /// suite exists to hold still.
        let pairing: RotaryPairing
        let activation: ActivationFunction
        let prompt: [Int]
        let expected: [Int]
    }

    /// Qwen2.5 0.5B Instruct, Q8_0 — `Qwen/Qwen2.5-0.5B-Instruct-GGUF`,
    /// `qwen2.5-0.5b-instruct-q8_0.gguf`.
    ///
    /// The priority checkpoint. `qwen2` is the largest family on llama.cpp's
    /// halved side after Gemma, it carries a bias on all three attention
    /// projections and none on the feed-forward, and until this file existed the
    /// only halved-rotation evidence in the package was one Gemma.
    static let qwen2 = Checkpoint(
        file: "qwen2.5-0.5b-instruct-q8_0.gguf",
        family: "qwen2", pairing: .halved, activation: .silu,
        prompt: [
            2132, 374, 7040, 311, 79807, 458, 1197, 38940, 6073, 11, 27292, 291, 448, 1657,
            10779, 315, 1657, 12829, 11, 448, 19654, 25083, 389, 279, 77206, 11, 448, 5257,
            40811, 1320, 14810, 911, 11, 323, 448, 61900, 71079, 1526, 279, 40269, 9393, 11,
            323, 311, 8708, 429, 1493, 24940, 2652, 20346,
        ],
        expected: [
            323, 93503, 2652, 946, 86, 16253, 14744, 525, 537, 16234, 279, 1102, 315, 279,
            5810, 8437, 315, 6993, 11, 714, 525, 1083, 279, 1102,
        ])

    /// Qwen3 0.6B, Q8_0 — `Qwen/Qwen3-0.6B-GGUF`, `Qwen3-0.6B-Q8_0.gguf`.
    ///
    /// Structurally distinct from Qwen2.5 and not a second sample of it: Qwen3
    /// normalises the queries and the keys per head before rotating them, states
    /// a head width of 128 against an embedding width of 1024 over 16 heads —
    /// so `attention.key_length` is load-bearing rather than derivable — and
    /// drops the attention biases Qwen2.5 carries.
    static let qwen3 = Checkpoint(
        file: "Qwen3-0.6B-Q8_0.gguf",
        family: "qwen3", pairing: .halved, activation: .silu,
        prompt: [
            2132, 374, 7040, 311, 79807, 458, 1197, 38940, 6073, 11, 27292, 291, 448, 1657,
            10779, 315, 1657, 12829, 11, 448, 19654, 25083, 389, 279, 77206, 11, 448, 5257,
            40811, 1320, 14810, 911, 11, 323, 448, 61900, 71079, 1526, 279, 40269, 9393, 11,
            323, 311, 8708, 429, 1493, 24940, 2652, 20346,
        ],
        expected: [
            323, 6233, 2513, 11, 892, 525, 773, 1753, 803, 1091, 17524, 6171, 11, 525, 304,
            2097, 279, 1602, 27491, 315, 2272, 13, 1096, 374,
        ])

    /// TinyLlama 1.1B Chat, Q4_K_M — `TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF`,
    /// `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf`.
    ///
    /// The interleaved side, proved on something that is not SmolLM2. It is the
    /// same `llama` family and a deliberately different checkpoint: a
    /// SentencePiece vocabulary rather than a byte-level BPE one, grouped-query
    /// attention at 32 heads over 4 key/value heads, and a head width of 64.
    /// Without it, "the interleaved branch works" rested on six quantisations of
    /// a single 135M file.
    static let tinyLlama = Checkpoint(
        file: "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
        family: "llama", pairing: .interleaved, activation: .silu,
        prompt: [
            1, 739, 338, 8031, 304, 21030, 1526, 9632, 385, 875, 2521, 29881, 9124, 29892,
            13950, 287, 411, 1784, 18577, 310, 1784, 17690, 29892, 411, 17952, 23623, 373,
            278, 27089, 267, 29892, 411, 5164, 17564, 29879, 1652, 5367, 1048, 29892, 322,
            411, 6365, 1516, 29349, 1847, 1549, 278, 5625, 29886, 8437, 29892, 322, 304,
            9432, 393, 1438, 19430, 368, 13319,
        ],
        expected: [
            15454, 267, 29892, 607, 526, 278, 664, 310, 5199, 6567, 29892, 526, 541, 278,
            664, 310, 278, 1361, 310, 4177, 29892, 1058, 29892, 297,
        ])

    /// SmolLM2 135M Instruct, Q8_0 — the control.
    ///
    /// The architecture the whole matrix used to consist of, run through the
    /// same path as the four above so that a failure in this suite can be read.
    /// If every case fails together the suite is wrong; if this one passes and
    /// another does not, the *architecture* is what differs.
    static let smolLM2 = Checkpoint(
        file: "SmolLM2-135M-Instruct-Q8_0.gguf",
        family: "llama", pairing: .interleaved, activation: .silu,
        prompt: [
            1589, 314, 3684, 288, 32985, 354, 35547, 5461, 28, 17033, 770, 351, 800, 2109,
            282, 800, 5479, 28, 351, 4255, 12027, 335, 260, 28256, 28, 351, 1461, 7027, 832,
            9584, 563, 28, 284, 351, 16023, 35354, 738, 260, 14456, 3103, 28, 284, 288, 2741,
            338, 623, 27703, 1276, 8020,
        ],
        expected: [
            3401, 359, 441, 7475, 5070, 3401, 282, 260, 9256, 28, 564, 359, 28, 281, 1027,
            28, 260, 1035, 9615, 282, 260, 905, 2581, 30,
        ])

    static let all: [Checkpoint] = [qwen2, qwen3, tinyLlama, smolLM2]

    /// A real file this runtime declines, and the reason it gives.
    ///
    /// Kept beside the checkpoints that pass because a refusal that fires is a
    /// result, not an absence of one — and because the difference between "this
    /// family is refused" and "this family was never tried" is exactly the
    /// difference the coverage record exists to state.
    struct Refusal: Sendable {
        let file: String
        /// The family, for the record. Read from the file, not asserted: the
        /// refusal can happen before the architecture is parsed.
        let family: String
        /// A fragment of the error the loader raises, matched rather than
        /// compared whole so that the detail can be reworded.
        let because: String
    }

    /// OLMo-2 1B Instruct, Q4_K_M — `allenai/OLMo-2-0425-1B-Instruct-GGUF`,
    /// `OLMo-2-0425-1B-Instruct-Q4_K_M.gguf`.
    ///
    /// Downloaded to widen the halved side beyond Qwen, and refused twice over,
    /// which is the honest outcome and worth writing down both times.
    ///
    /// - The **tokeniser** declines it first: the header names a `dbrx`
    ///   pre-tokeniser this package does not implement, which is why
    ///   `bench.py verify` reports it UNSUPPORTED and never reaches the model.
    /// - Feeding identifiers goes past that and reaches the **tensor layout**,
    ///   which declines it too. OLMo-2 normalises *after* attention and after
    ///   the feed-forward instead of before, so it ships no `attn_norm.weight`
    ///   at all. This runtime normalises before each sub-block and optionally
    ///   after; it cannot express before-less.
    ///
    /// The rotary pairing is not what stops it — `olmo2` is on llama.cpp's
    /// halved side and this loader now agrees — so this file does not extend the
    /// pairing evidence. It is recorded so the next person does not spend the
    /// download finding that out again.
    ///
    /// The refusal matched here is the second one. Through `BasaltRun` — and so
    /// through `bench.py` — the first fires instead and reads
    /// `unsupportedPreTokenizer("dbrx")`.
    static let olmo2 = Refusal(
        file: "OLMo-2-0425-1B-Instruct-Q4_K_M.gguf", family: "olmo2", because: "attn_norm")

    /// TinyLlama 1.1B Chat at Q2_K is **no longer refused** and so is no longer
    /// listed here.
    ///
    /// It was the control for the quantisation axis, showing that a refusal
    /// could be about a block layout rather than a family. That is now settled
    /// the other way: `Q2_K` and the `Q3_K` tensors a `Q2_K_M` mix carries
    /// alongside it both decode, on the host and on Metal, and the file
    /// continues this suite's short prompt exactly as llama.cpp continues it.
    ///
    /// Its gate moved rather than disappeared. A text comparison still cannot
    /// grade it — TinyLlama's SentencePiece splits the benchmark prompt into
    /// 892 pieces where llama.cpp makes 889, which is why ``tinyLlama`` is
    /// excluded from the default set too — so the decoder is held by
    /// `Q2KAgreementTests`, which reads the same 45 tensors through this
    /// packing and through the trusted `Q4_K_M` reading of the same weights.
    static let refused: [Refusal] = [olmo2]
}
