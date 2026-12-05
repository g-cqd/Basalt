#if HuggingFaceTokenizers
    import Hub

    enum GGUFTokenizerConfiguration {
        static func configurations(
            for vocabulary: GGUFVocabulary
        ) throws(TokenizerError) -> (settings: Config, data: Config) {
            (settings: settings(for: vocabulary), data: try data(for: vocabulary))
        }

        /// The `tokenizer_config.json` equivalent.
        private static func settings(for vocabulary: GGUFVocabulary) -> Config {
            var fields: [BinaryDistinctString: Config] = [
                // `LlamaTokenizer` (HF) discards the declared normalizer and forces a Metaspace pre-tokenizer that *always* prepends `▁` — right for Llama/Mistral, wrong for Gemma (`add_space_prefix` false), so a SentencePiece vocabulary that doesn't prefix a space takes the plain `PreTrainedTokenizer` class instead.
                "tokenizer_class": Config(Self.tokenizerClass(for: vocabulary)),
                "clean_up_tokenization_spaces": Config(false),
                "add_bos_token": Config(vocabulary.prependsBeginOfSequence),
                "add_eos_token": Config(vocabulary.appendsEndOfSequence),
                // llama.cpp's SentencePiece path uses `legacy: false`, which makes the metaspace prepend happen once at the front of the text rather than once per pre-token.
                "legacy": Config(false)
            ]
            func token(_ name: String, _ identifier: Int?) {
                guard let identifier, vocabulary.tokens.indices.contains(identifier) else { return }
                fields[BinaryDistinctString(name)] = Config(vocabulary.tokens[identifier])
            }
            token("bos_token", vocabulary.beginOfSequence)
            token("eos_token", vocabulary.endOfSequence)
            token("unk_token", vocabulary.unknown)
            token("pad_token", vocabulary.padding)
            if let chatTemplate = vocabulary.chatTemplate {
                fields["chat_template"] = Config(chatTemplate)
            }
            return Config(fields)
        }

        private static func tokenizerClass(for vocabulary: GGUFVocabulary) -> String {
            switch vocabulary.model {
                case .byteLevelBPE: "GPT2Tokenizer"
                case .sentencePiece: vocabulary.prefixesSpace ? "LlamaTokenizer" : "PreTrainedTokenizer"
            }
        }

        /// The `tokenizer.json` equivalent.
        private static func data(for vocabulary: GGUFVocabulary) throws(TokenizerError) -> Config {
            var vocab: [BinaryDistinctString: Config] = [:]
            vocab.reserveCapacity(vocabulary.tokens.count)
            var addedTokens: [Config] = []
            for (identifier, token) in vocabulary.tokens.enumerated() {
                vocab[BinaryDistinctString(Array(token.utf16))] = Config(identifier)
                let type = vocabulary.tokenTypes[identifier]
                guard type.isLiteral, type != .unused else { continue }
                addedTokens.append(
                    Config([
                        "id": Config(identifier),
                        "content": Config(token),
                        // Added tokens are matched before anything is split or merged (stops `<|im_start|>` being spelled out of its parts), and text containing those characters still round-trips.
                        "special": Config(type.isControl),
                        "lstrip": Config(false),
                        "rstrip": Config(false),
                        "normalized": Config(false)
                    ]))
            }

            var model: [BinaryDistinctString: Config] = [
                "type": "BPE",
                "merges": Config(try merges(for: vocabulary).map { Config([verbatim($0.0), verbatim($0.1)]) }),
                "vocab": Config(vocab),
                "byte_fallback": Config(vocabulary.model == .sentencePiece),
                "fuse_unk": Config(vocabulary.model == .sentencePiece),
                "ignore_merges": Config(false)
            ]
            if let unknown = vocabulary.unknown, vocabulary.tokens.indices.contains(unknown) {
                model["unk_token"] = Config(vocabulary.tokens[unknown])
            }

            var fields: [BinaryDistinctString: Config] = [
                "version": "1.0",
                "added_tokens": Config(addedTokens),
                "model": Config(model)
            ]
            switch vocabulary.model {
                case .byteLevelBPE:
                    fields["pre_tokenizer"] = try GGUFPreTokenizer.configuration(
                        named: vocabulary.preTokenizerName)
                    fields["decoder"] = Config(["type": "ByteLevel"])
                case .sentencePiece:
                    fields["normalizer"] = sentencePieceNormalizer(
                        prefixingSpace: vocabulary.prefixesSpace)
                    fields["decoder"] = sentencePieceDecoder(strippingPrefix: vocabulary.prefixesSpace)
            }
            return Config(fields)
        }

        /// The dependency's String initializer bridges through NSString and iterates Characters; direct code units preserve the same identity without that work for every merge.
        private static func verbatim(_ text: String) -> Config {
            Config(BinaryDistinctString(Array(text.utf16)))
        }

        /// The merge table, shipped or recovered from scores; a SentencePiece vocabulary with neither can't be encoded at all.
        private static func merges(
            for vocabulary: GGUFVocabulary
        ) throws(TokenizerError) -> [(String, String)] {
            if !vocabulary.merges.isEmpty { return vocabulary.merges }
            guard vocabulary.model == .sentencePiece, let scores = vocabulary.scores else {
                throw TokenizerError.missingVocabulary(key: GGUFVocabulary.Key.merges)
            }
            return SentencePieceMerges.derive(
                tokens: vocabulary.tokens, scores: scores,
                excluding: vocabulary.literalIdentifiers.union(byteIdentifiers(of: vocabulary)))
        }

        private static func byteIdentifiers(of vocabulary: GGUFVocabulary) -> Set<Int> {
            var identifiers: Set<Int> = []
            for (identifier, type) in vocabulary.tokenTypes.enumerated() where type == .byte {
                identifiers.insert(identifier)
            }
            return identifiers
        }

        /// SentencePiece's normalizer: spaces become `▁`, and the text gets one in front unless the checkpoint turned that off.
        private static func sentencePieceNormalizer(prefixingSpace: Bool) -> Config {
            var stages: [Config] = []
            if prefixingSpace {
                stages.append(Config(["type": "Prepend", "prepend": Config(String(metaspace))]))
            }
            stages.append(
                Config([
                    "type": "Replace",
                    "pattern": Config(["String": " "]),
                    "content": Config(String(metaspace))
                ]))
            return Config(["type": "Sequence", "normalizers": Config(stages)])
        }

        /// The inverse: `▁` back to a space, `<0xNN>` back to bytes, and the prepended space taken off the front again.
        private static func sentencePieceDecoder(strippingPrefix: Bool) -> Config {
            var stages: [Config] = [
                Config([
                    "type": "Replace",
                    "pattern": Config(["String": Config(String(metaspace))]),
                    "content": " "
                ]),
                Config(["type": "ByteFallback"]),
                Config(["type": "Fuse"])
            ]
            if strippingPrefix {
                stages.append(
                    Config(["type": "Strip", "content": " ", "start": Config(1), "stop": Config(0)]))
            }
            return Config(["type": "Sequence", "decoders": Config(stages)])
        }

        private static let metaspace = Character(PieceEncoding.metaspace)
    }

#endif
