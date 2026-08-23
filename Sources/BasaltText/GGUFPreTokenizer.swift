import Hub

/// The rule that splits text before any merging happens, named by
/// `tokenizer.ggml.pre`.
///
/// This is the sharpest edge in the whole module and the reason it refuses
/// rather than guesses. GGUF stores the vocabulary and the merge table in full,
/// but for the *pre-tokenizer* it stores only a name — llama.cpp keeps the
/// regular expressions in its own source and looks them up by that name. Two
/// checkpoints with byte-identical tokens and merges produce different ids
/// under different splits, and the difference is not a crash or a garbled
/// character: it is a prompt the model understands slightly less well, forever.
///
/// So the table below holds only splits transcribed from a `tokenizer.json`
/// that Hugging Face publishes for a model in that family, and anything absent
/// from it is refused by name. That rule earns its keep: the families do *not*
/// group the way their names suggest. OLMo 2 uses Llama 3's regex with
/// `behavior: "Removed"` and `invert: true` rather than `"Isolated"`; Falcon
/// runs punctuation, byte-level, digits and a split in sequence. Grouping any
/// of them by family resemblance would produce a tokenizer that works.
enum GGUFPreTokenizer {
    /// The pre-tokenizer configuration for a named split, in the shape
    /// `tokenizer.json` writes it.
    ///
    /// - Throws: ``TokenizerError/unsupportedPreTokenizer(_:)`` for a name not
    ///   in the table.
    /// - Complexity: O(1).
    static func configuration(named name: String) throws(TokenizerError) -> Config {
        switch name {
        // openai-community/gpt2. `use_regex` is left unstated there and defaults
        // to true, which selects GPT-2's own split inside `ByteLevel`.
        case "gpt-2":
            byteLevel(usingRegex: true)

        // HuggingFaceTB/SmolLM2-135M-Instruct: digits taken apart first, then
        // GPT-2's split.
        case "smollm":
            Config([
                "type": "Sequence",
                "pretokenizers": [
                    Config(["type": "Digits", "individual_digits": true]),
                    byteLevel(usingRegex: true),
                ],
            ])

        // mlx-community/Llama-3.2-3B-Instruct-4bit. Llama 3 replaced the split
        // with an explicit regex and turned `ByteLevel`'s own off.
        case "llama3", "llama-v3", "llama-bpe":
            split(
                #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"#
                    + #"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#)

        // Qwen/Qwen2.5-0.5B-Instruct: Llama 3's split with digits taken one at
        // a time.
        case "qwen2":
            split(
                #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"#
                    + #"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#)

        default:
            throw TokenizerError.unsupportedPreTokenizer(name)
        }
    }

    /// What llama.cpp assumes when a file states no split, and what this module
    /// therefore refuses under.
    ///
    /// Refusing looks harsh for a file that simply predates the key — llama.cpp
    /// added it in 2024, and older conversions have none — until you read what
    /// llama.cpp does next: it selects a fallback that is *not* GPT-2's split
    /// despite the name, and prints that generation quality will be degraded
    /// and the model should be regenerated. A byte-level vocabulary that does
    /// not say how it splits cannot be tokenised correctly by anyone, so this
    /// says so instead of producing ids that are almost right.
    static let defaultName = "default"

    private static func byteLevel(usingRegex useRegex: Bool) -> Config {
        Config([
            "type": "ByteLevel",
            // False for every checkpoint here: a leading space belongs to the
            // caller's text, and inserting one shifts the first token of every
            // prompt.
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": Config(useRegex),
        ])
    }

    /// An explicit split followed by byte-level encoding with its own split
    /// disabled, which is how `tokenizer.json` spells this shape.
    private static func split(_ pattern: String) -> Config {
        Config([
            "type": "Sequence",
            "pretokenizers": [
                Config([
                    "type": "Split",
                    "pattern": Config(["Regex": Config(pattern)]),
                    // Isolated: the matched run *is* a piece, rather than a
                    // delimiter to be dropped. OLMo 2 spells the same regex
                    // with `Removed` and `invert`, which is why this is
                    // per-family rather than shared.
                    "behavior": "Isolated",
                    "invert": false,
                ]),
                byteLevel(usingRegex: false),
            ],
        ])
    }
}
