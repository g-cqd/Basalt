import Foundation

#if HuggingFaceTokenizers
    import Hub
#endif

/// GGUF stores the pre-tokenizer only as a name (llama.cpp keeps the actual regex in its own source, looked up by that name, and a wrong mapping is not a crash but a prompt understood slightly less well, forever); the table below holds only splits transcribed from a real published `tokenizer.json`, refusing anything absent, because families do not group by name resemblance — OLMo 2 uses Llama 3's regex with different behavior/invert flags, and Falcon runs a 4-stage sequence.
enum GGUFPreTokenizer {
    #if HuggingFaceTokenizers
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
                            byteLevel(usingRegex: true)
                        ]
                    ])

                // mlx-community/Llama-3.2-3B-Instruct-4bit: Llama 3 replaced the split with an explicit regex and turned ByteLevel's own off.
                case "llama3", "llama-v3", "llama-bpe":
                    split(
                        #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"#
                            + #"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#)

                // allenai/OLMo-2-0425-1B-Instruct: Llama 3's regex to the byte, spelled
                // Removed/inverted rather than Isolated. Same segmentation, and the
                // name is `dbrx` only because that is the entry llama.cpp's table
                // reuses for it — resemblance of names is exactly what this table
                // refuses to reason from, so it is transcribed from OLMo 2's own
                // published tokenizer.json.
                case "dbrx", "olmo2":
                    split(
                        #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"#
                            + #"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#,
                        behaviour: "Removed", invert: true)

                case "qwen2":
                    split(
                        #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"#
                            + #"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#)

                // Qwen3.5 & Qwen4: the Qwen2 split with combining marks (`\p{M}`) counted as letters, so a word with
                // an accent written as a base letter and a mark stays one piece. Transcribed from llama.cpp's table
                // (`LLAMA_VOCAB_PRE_TYPE_QWEN35`, also mapped to `tokenizer_pre == "qwen4"`).
                case "qwen35", "qwen4":
                    split(
                        #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"#
                            + #"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#)

                // Llama 4 / Muse-Glimmer / Inkling-2 (`LLAMA_VOCAB_PRE_TYPE_GPT4O` / o200k split in llama.cpp):
                // case-split Tekken words with optional English contractions, 1-3 digit runs, and slash-preserving punctuation.
                case "llama4", "inkling2", "gpt-4o":
                    split(
                        #"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"#
                            + #"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"#
                            + #"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"#)

                default:
                    throw TokenizerError.unsupportedPreTokenizer(name)
            }
        }

    #endif

    /// llama.cpp added this key in 2024; a file predating it has none, and llama.cpp's own fallback for that case is not GPT-2's split despite appearances — it prints that generation quality will be degraded and the model should be regenerated, so this refuses rather than reproducing that silently.
    static let defaultName = "default"

    #if HuggingFaceTokenizers
        private static func byteLevel(usingRegex useRegex: Bool) -> Config {
            Config([
                "type": "ByteLevel",
                // False for every checkpoint here: a leading space belongs to the caller's text, and inserting one would shift the first token of every prompt.
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": Config(useRegex)
            ])
        }

        /// `behaviour`: `Isolated` keeps the matched run as a piece. `Removed`
        /// with `invert` true is the same segmentation spelled inside out —
        /// the match is what survives rather than what is dropped — and OLMo 2
        /// ships Llama 3's exact regex that way, which is why these are
        /// parameters and not constants.
        private static func split(
            _ pattern: String, behaviour: String = "Isolated", invert: Bool = false
        ) -> Config {
            Config([
                "type": "Sequence",
                "pretokenizers": [
                    Config([
                        "type": "Split",
                        "pattern": Config(["Regex": Config(pattern)]),
                        "behavior": Config(behaviour),
                        "invert": Config(invert)
                    ]),
                    byteLevel(usingRegex: false)
                ]
            ])
        }
    #endif
}
