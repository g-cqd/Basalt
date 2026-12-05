#if HuggingFaceTokenizers
    import BasaltCore
    public import Foundation
    import Hub
    import Tokenizers

    extension ModelTokenizer {
        public init(huggingFaceDirectory directory: URL) throws(TokenizerError) {
            let dataURL = directory.appendingPathComponent("tokenizer.json")
            guard FileManager.default.fileExists(atPath: dataURL.path) else {
                throw TokenizerError.missingTokenizerFile(path: dataURL.path)
            }
            let data = try Self.configuration(at: dataURL)
            let settings =
                try Self.optionalConfiguration(
                    at: directory.appendingPathComponent("tokenizer_config.json"))
                ?? Config([BinaryDistinctString: Config]())

            let encoding = try Self.pieceEncoding(ofDecoder: data["decoder"])
            let encoder = try Self.tokenizer(settings: settings, data: data)

            let addedTokens = data["addedTokens"].array(or: [])
            let vocabularySize = Self.vocabularySize(model: data["model"], addedTokens: addedTokens)
            var tokens: [String] = []
            tokens.reserveCapacity(vocabularySize)
            for identifier in 0 ..< vocabularySize {
                tokens.append(encoder.convertIdToToken(identifier) ?? "")
            }

            var literals: Set<Int> = []
            var control: Set<Int> = []
            for added in addedTokens {
                guard let identifier = added["id"].integer() else { continue }
                literals.insert(identifier)
                if added["special"].boolean(or: false) { control.insert(identifier) }
            }

            let declared = try Self.declaredIdentifiers(settings: settings, encoder: encoder)
            let specialTokens = SpecialTokens(
                beginOfSequence: declared.beginOfSequence,
                endOfSequence: declared.endOfSequence,
                padding: declared.padding,
                unknown: declared.unknown,
                terminators: Self.terminators(in: directory)
                    .union(
                        Self.endOfGenerationIdentifiers(in: tokens)),
                control: control,
                prependsBeginOfSequence: settings["addBosToken"].boolean(or: declared.beginOfSequence != nil),
                appendsEndOfSequence: settings["addEosToken"].boolean(or: false))

            self.init(
                encoder: encoder,
                pieces: try TokenPieces(tokens: tokens, encoding: encoding, literals: literals),
                vocabularySize: vocabularySize,
                specialTokens: specialTokens,
                chatTemplate: try Self.chatTemplate(
                    in: settings, directory: directory,
                    tokenStrings: Self.tokenStrings(of: specialTokens, tokens: tokens)),
                prefixesSpace: Self.prefixesSpace(normalizer: data["normalizer"]))
        }

        /// Read from the decoder, not the pre-tokenizer: `ByteLevel` means GPT-2's byte alphabet, `ByteFallback` means SentencePiece pieces with `<0xNN>` escapes — a transformers-converted SentencePiece vocabulary carries a `Metaspace` pre-tokenizer under one setting and none under another, so the pre-tokenizer is not a reliable signal.
        static func pieceEncoding(ofDecoder decoder: Config) throws(TokenizerError) -> PieceEncoding {
            var stages = [decoder]
            var index = 0
            var sawByteLevel = false
            var sawByteFallback = false
            var names: [String] = []
            while index < stages.count {
                let stage = stages[index]
                index += 1
                guard let name = stage["type"].string() else { continue }
                names.append(name)
                switch name {
                    case "ByteLevel": sawByteLevel = true
                    case "ByteFallback": sawByteFallback = true
                    case "Sequence": stages.append(contentsOf: stage["decoders"].array(or: []))
                    default: break
                }
            }
            if sawByteLevel { return .byteLevel }
            if sawByteFallback { return .sentencePiece }
            throw TokenizerError.unsupportedVocabularyModel(
                "tokenizer.json decoder \(names.isEmpty ? "(absent)" : names.joined(separator: "+"))")
        }

        /// Read from the `Prepend` stage, not assumed by family: Llama prepends a space and Gemma does not, and getting it wrong shifts every decoded string by one space.
        static func prefixesSpace(normalizer: Config) -> Bool {
            var stages = [normalizer]
            var index = 0
            while index < stages.count {
                let stage = stages[index]
                index += 1
                switch stage["type"].string() {
                    case "Prepend":
                        if stage["prepend"].string() == String(PieceEncoding.metaspace) { return true }
                    case "Sequence":
                        stages.append(contentsOf: stage["normalizers"].array(or: []))
                    default: break
                }
            }
            return false
        }

        /// Computed from the max id, not the entry count: added tokens sit above the model's own range (Llama 3.2: 128,000 merged + 256 added), and sizing by count would leave control tokens without bytes.
        static func vocabularySize(model: Config, addedTokens: [Config]) -> Int {
            var bound = 0
            for (_, identifier) in model["vocab"].dictionary(or: [:]) {
                bound = Swift.max(bound, (identifier.integer() ?? -1) + 1)
            }
            for added in addedTokens {
                bound = Swift.max(bound, (added["id"].integer() ?? -1) + 1)
            }
            return bound
        }

        /// The four special tokens `tokenizer_config.json` names, resolved to identifiers.
        struct DeclaredIdentifiers {
            let beginOfSequence: Int?
            let endOfSequence: Int?
            let padding: Int?
            let unknown: Int?
        }

        static func declaredIdentifiers(
            settings: Config, encoder: any Tokenizers.Tokenizer
        ) throws(TokenizerError) -> DeclaredIdentifiers {
            func identifier(_ key: String) -> Int? {
                let value = settings[BinaryDistinctString(key)]
                // The field is a bare string in some exports and an object with a content field in others; both are current.
                guard let text = value.string() ?? value["content"].string() else { return nil }
                return encoder.convertTokenToId(text)
            }
            return DeclaredIdentifiers(
                beginOfSequence: identifier("bos_token"),
                endOfSequence: identifier("eos_token"),
                padding: identifier("pad_token"),
                unknown: identifier("unk_token")
            )
        }

        /// config.json/generation_config.json are the only place a *set* of EOS ids appears — Llama 3.2 declares `[128001, 128008, 128009]` in config.json vs. one name in tokenizer_config.json; a file that fails to parse contributes nothing rather than failing the load.
        static func terminators(in directory: URL) -> Set<Int> {
            var identifiers: Set<Int> = []
            for name in ["config.json", "generation_config.json"] {
                let url = directory.appendingPathComponent(name)
                guard let config = try? Self.optionalConfiguration(at: url) else { continue }
                let value = config["eosTokenId"]
                if let single = value.integer() {
                    identifiers.insert(single)
                } else {
                    identifiers.formUnion(value.array(or: []).compactMap { $0.integer() })
                }
            }
            return identifiers
        }

        static func chatTemplate(
            in settings: Config, directory: URL, tokenStrings: [String: String]
        ) throws(TokenizerError) -> ChatTemplate? {
            let sidecar = directory.appendingPathComponent("chat_template.jinja")
            if let source = try? String(contentsOf: sidecar, encoding: .utf8) {
                return try ChatTemplate(source: source, tokenStrings: tokenStrings)
            }
            let value = settings["chatTemplate"]
            if let source = value.string() {
                return try ChatTemplate(source: source, tokenStrings: tokenStrings)
            }
            for entry in value.array(or: []) where entry["name"].string() == "default" {
                guard let source = entry["template"].string() else { continue }
                return try ChatTemplate(source: source, tokenStrings: tokenStrings)
            }
            return nil
        }

        static func configuration(at url: URL) throws(TokenizerError) -> Config {
            try HuggingFaceConfiguration.read(at: url)
        }

        static func optionalConfiguration(at url: URL) throws(TokenizerError) -> Config? {
            guard FileManager.default.fileExists(atPath: url.path) else { return nil }
            return try configuration(at: url)
        }
    }

#endif
