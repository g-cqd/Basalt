import Foundation
import Testing

/// Real checkpoints this suite validates vocabularies against.
///
/// The same arrangement as the other suites': kept out of the repository, and
/// discovered rather than required, so a machine that has not fetched them
/// still builds and mostly runs. A test that needs one skips with the path in
/// the message.
///
/// Three families rather than one, because a tokenizer is only as validated as
/// the shapes it has seen and the three differ in every way that matters:
///
/// | fixture | `tokenizer.ggml.model` | split | pieces | merges |
/// | --- | --- | --- | --- | --- |
/// | SmolLM2-135M | `gpt2` | `smollm` | byte-level | shipped |
/// | TinyLlama-1.1B | `llama` | — | SentencePiece | shipped |
/// | Llama-3.2-3B (MLX) | *sidecar* | `llama3` | byte-level | shipped |
enum ModelFixtures {
    /// Where the harness puts downloaded models.
    static let directory = URL(fileURLWithPath: "/tmp/basalt-models")

    /// Six quantisations of the same 135M byte-level-BPE model.
    static func gguf(_ quantisation: String) -> URL {
        directory.appendingPathComponent("SmolLM2-135M-Instruct-\(quantisation).gguf")
    }

    static var allGGUFQuantisations: [String] {
        ["Q4_0", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "f16"]
    }

    /// A SentencePiece vocabulary, which no SmolLM2 build exercises: `▁` for
    /// spaces, a `<0xNN>` byte range, an `<unk>`, and a merge table whose
    /// entries are pieces rather than byte-alphabet strings.
    ///
    /// `TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF`, file
    /// `tinyllama-1.1b-chat-v1.0.Q2_K.gguf` — the smallest quantisation of the
    /// smallest Llama-architecture chat model, chosen because the vocabulary is
    /// what is under test and the weights are never read.
    static var sentencePieceGGUF: URL {
        directory.appendingPathComponent("TinyLlama-1.1B-Chat-v1.0.Q2_K.gguf")
    }

    /// A SentencePiece vocabulary that does **not** prefix a space, and the
    /// largest one available: 262,144 pieces and 514,906 merges.
    ///
    /// Worth its own fixture because it disagrees with TinyLlama on the two
    /// settings that are invisible until they are wrong. It sets
    /// `add_space_prefix` false, which shifts the first token of every string
    /// if the encoder prepends one anyway; and its merge table contains
    /// `"▁ह ै"`, whose right-hand piece opens with a combining mark that Swift
    /// fuses to the separating space, so a merge split written in `Character`s
    /// finds no separator at all.
    ///
    /// `unsloth/gemma-4-E4B-it-GGUF`, file `gemma-4-E4B-it-UD-IQ2_M.gguf`.
    static var largeSentencePieceGGUF: URL {
        directory.appendingPathComponent("gemma-4-E4B-it-UD-IQ2_M.gguf")
    }

    /// The `tokenizer.json` and `tokenizer_config.json` Hugging Face ships for
    /// a model whose GGUF build is also a fixture.
    ///
    /// The oracle for the part of this module that could be silently wrong.
    /// GGUF stores a vocabulary as flat tables and a name for the split rule;
    /// this module turns that back into the `tokenizer.json` the model was
    /// published with, and the only way to know the reconstruction is right is
    /// to encode the same text through both and compare ids. Round-trips do not
    /// catch it — a merge table applied in the wrong order still decodes to
    /// what it encoded.
    ///
    /// Fetch with:
    /// ```
    /// for f in tokenizer.json tokenizer_config.json; do
    ///   curl -sL -o /tmp/basalt-models/reference/SmolLM2-135M-Instruct/$f \
    ///     https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/$f
    ///   curl -sL -o /tmp/basalt-models/reference/TinyLlama-1.1B-Chat-v1.0/$f \
    ///     https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/resolve/main/$f
    /// done
    /// ```
    static func reference(_ model: String) -> URL {
        directory.appendingPathComponent("reference/\(model)")
    }

    /// An MLX 4-bit export, in the Hugging Face cache layout.
    static var mlxDirectory: URL? {
        let cache = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(
                ".cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots")
        guard
            let snapshots = try? FileManager.default.contentsOfDirectory(
                at: cache, includingPropertiesForKeys: nil)
        else { return nil }
        return snapshots.first {
            FileManager.default.fileExists(atPath: $0.appendingPathComponent("config.json").path)
        }
    }

    /// Skips the calling test unless `url` exists. A missing checkpoint cancels the test, naming the file, so a
    /// machine without the downloads runs green on everything else instead of red on what it cannot check.
    static func require(_ url: URL, _ comment: Comment) throws -> URL {
        guard FileManager.default.fileExists(atPath: url.path) else {
            try Test.cancel("fixture missing: \(url.path) — \(comment.description)")
        }
        return url
    }

    /// Skips the calling test unless an MLX checkpoint is in the Hugging Face cache.
    static func requireMLX(_ comment: Comment) throws -> URL {
        guard let directory = mlxDirectory else {
            try Test.cancel("fixture missing: an MLX checkpoint in the Hugging Face cache — \(comment.description)")
        }
        return directory
    }

    /// Text that has broken a tokenizer somewhere.
    ///
    /// Every entry is here because a specific mechanism gets it wrong: runs of
    /// whitespace because byte-level splits treat them as one pre-token and
    /// SentencePiece collapses them; leading and trailing spaces because the
    /// metaspace prepend adds one and the decoder's `Strip` takes one off;
    /// multi-byte scalars because a piece boundary lands inside them; the
    /// literal spelling of a control token because added-token matching runs
    /// before merging and will happily turn text into markup.
    static let roundTripSamples: [String] = [
        "hello",
        "Hello, world!",
        " leading space",
        "trailing space ",
        "  two  spaces  between  words  ",
        "\ttab\tseparated\t",
        "line\nbreak\r\nand carriage return",
        "punctuation: ;:'\"[]{}()<>|\\/@#$%^&*~`",
        "numbers 0 1 42 1234567890 3.14159 -7e-9",
        "MiXeD CaSe AND UPPER and lower",
        "emoji 😀 and 👩‍👩‍👧‍👦 and 🇫🇷",
        "CJK 日本語のテキスト、中文文本，한국어 텍스트",
        "accents éàüñçøåΩ∑´®†¥¨ˆøπ",
        "combining a\u{0301}e\u{0308}o\u{0303}",
        "right-to-left العربية and עברית",
        "control token text <|im_start|> and <|endoftext|> and </s> and <s>",
        "byte fallback <0x0A> <0xFF>",
        "code: for (int i = 0; i < n; i++) { total += a[i]; }",
        "json {\"key\": [1, 2, {\"nested\": null}]}",
        "the quick brown fox jumps over the lazy dog " + String(repeating: "long ", count: 40)
    ]
}
