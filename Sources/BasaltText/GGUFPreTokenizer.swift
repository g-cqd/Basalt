import Hub

/// GGUF stores the pre-tokenizer only as a name (llama.cpp keeps the actual regex in its own source, looked up by that name, and a wrong mapping is not a crash but a prompt understood slightly less well, forever); the table below holds only splits transcribed from a real published `tokenizer.json`, refusing anything absent, because families do not group by name resemblance — OLMo 2 uses Llama 3's regex with different behavior/invert flags, and Falcon runs a 4-stage sequence.
enum GGUFPreTokenizer {
    static func configuration(named name: String) throws(TokenizerError) -> Config {
        switch name {
        // openai-community/gpt2: use_regex is left unstated and defaults to true, selecting GPT-2's own split inside ByteLevel.
        case "gpt-2":
            byteLevel(usingRegex: true)

        case "smollm":
            Config([
                "type": "Sequence",
                "pretokenizers": [
                    Config(["type": "Digits", "individual_digits": true]),
                    byteLevel(usingRegex: true),
                ],
            ])

        // mlx-community/Llama-3.2-3B-Instruct-4bit: Llama 3 replaced the split with an explicit regex and turned ByteLevel's own off.
        case "llama3", "llama-v3", "llama-bpe":
            split(
                #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"#
                    + #"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#)

        case "qwen2":
            split(
                #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"#
                    + #"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#)

        default:
            throw TokenizerError.unsupportedPreTokenizer(name)
        }
    }

    /// llama.cpp added this key in 2024; a file predating it has none, and llama.cpp's own fallback for that case is not GPT-2's split despite appearances — it prints that generation quality will be degraded and the model should be regenerated, so this refuses rather than reproducing that silently.
    static let defaultName = "default"

    private static func byteLevel(usingRegex useRegex: Bool) -> Config {
        Config([
            "type": "ByteLevel",
            // False for every checkpoint here: a leading space belongs to the caller's text, and inserting one would shift the first token of every prompt.
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": Config(useRegex),
        ])
    }

    private static func split(_ pattern: String) -> Config {
        Config([
            "type": "Sequence",
            "pretokenizers": [
                Config([
                    "type": "Split",
                    "pattern": Config(["Regex": Config(pattern)]),
                    // Isolated: the matched run is a piece, not a delimiter to drop — OLMo 2 spells the same regex with Removed/invert instead, which is why this is per-family rather than shared.
                    "behavior": "Isolated",
                    "invert": false,
                ]),
                byteLevel(usingRegex: false),
            ],
        ])
    }
}
