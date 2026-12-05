#if HuggingFaceTokenizers
    public import BasaltCore
    import Foundation
    import Hub
    import Tokenizers

    public struct ModelTokenizer: TextTokenizer {
        private let encoder: any Tokenizers.Tokenizer

        private let pieces: TokenPieces

        public let vocabularySize: Int
        public let specialTokens: SpecialTokens
        public let chatTemplate: ChatTemplate?
        public let prefixesSpace: Bool

        init(
            encoder: any Tokenizers.Tokenizer,
            pieces: TokenPieces,
            vocabularySize: Int,
            specialTokens: SpecialTokens,
            chatTemplate: ChatTemplate?,
            prefixesSpace: Bool
        ) {
            self.encoder = encoder
            self.pieces = pieces
            self.vocabularySize = vocabularySize
            self.specialTokens = specialTokens
            self.chatTemplate = chatTemplate
            self.prefixesSpace = prefixesSpace
        }

        public init(weights: ModelWeights) throws(TokenizerError) {
            switch weights.tokenizer {
                case .embedded:
                    try self.init(ggufMetadata: weights.metadata)
                case .sidecarFile(let path):
                    try self.init(
                        huggingFaceDirectory: URL(fileURLWithPath: path).deletingLastPathComponent())
                case .absent:
                    throw TokenizerError.noTokenizer
            }
        }

        public init(ggufMetadata metadata: ModelMetadata) throws(TokenizerError) {
            let vocabulary = try GGUFVocabulary(metadata: metadata)
            let configurations = try GGUFTokenizerConfiguration.configurations(for: vocabulary)
            let encoder = try Self.tokenizer(
                settings: configurations.settings, data: configurations.data)
            let control = vocabulary.controlIdentifiers
            let pieces = try TokenPieces(
                tokens: vocabulary.tokens,
                encoding: vocabulary.model.pieceEncoding,
                literals: vocabulary.literalIdentifiers)
            let specialTokens = SpecialTokens(
                beginOfSequence: vocabulary.beginOfSequence,
                endOfSequence: vocabulary.endOfSequence,
                padding: vocabulary.padding,
                unknown: vocabulary.unknown,
                terminators: vocabulary.additionalTerminators.union(
                    Self.endOfGenerationIdentifiers(in: vocabulary.tokens)),
                control: control,
                prependsBeginOfSequence: vocabulary.prependsBeginOfSequence,
                appendsEndOfSequence: vocabulary.appendsEndOfSequence)
            self.init(
                encoder: encoder,
                pieces: pieces,
                vocabularySize: vocabulary.tokens.count,
                specialTokens: specialTokens,
                chatTemplate: try vocabulary.chatTemplate.map { source throws(TokenizerError) in
                    try ChatTemplate(
                        source: source,
                        tokenStrings: Self.tokenStrings(
                            of: specialTokens, tokens: vocabulary.tokens))
                },
                // Only SentencePiece adds a prefix space; a byte-level alphabet spells its own space and has no reason to.
                prefixesSpace: vocabulary.model == .sentencePiece && vocabulary.prefixesSpace)
        }

        public func encode(_ text: String, addingSpecialTokens: Bool) -> [Int] {
            encoder.encode(text: text, addSpecialTokens: addingSpecialTokens)
        }

        public func appendBytes(of identifier: Int, to bytes: inout [UInt8]) {
            pieces.appendBytes(of: identifier, to: &bytes)
        }

        public func token(for identifier: Int) -> String? {
            encoder.convertIdToToken(identifier)
        }

        public func identifier(for token: String) -> Int? {
            encoder.convertTokenToId(token)
        }

        static func tokenizer(
            settings: Config, data: Config
        ) throws(TokenizerError) -> any Tokenizers.Tokenizer {
            do {
                // strict: true refuses an unimplemented tokenizer_class rather than silently falling back to plain BPE — a vocabulary that degrades silently is worse than one that doesn't load.
                return try AutoTokenizer.from(tokenizerConfig: settings, tokenizerData: data, strict: true)
            } catch {
                throw TokenizerError.vocabularyRejected(reason: String(describing: error))
            }
        }

        /// Needed because a checkpoint routinely holds `<|eot_id|>` without naming it in any `*_token_id` key, and a loop that stops only on the declared EOS runs past the model's turn into the user's next one.
        /// The whole vocabulary is scanned, not just tokens classified as markup, because a checkpoint can mislabel this — Gemma 4 types `<eos>` as ordinary text — and llama.cpp scans everything for the same reason.
        static func endOfGenerationIdentifiers(in tokens: [String]) -> Set<Int> {
            var identifiers: Set<Int> = []
            for (identifier, token) in tokens.enumerated()
            where SpecialTokens.endOfGenerationTexts.contains(token) {
                identifiers.insert(identifier)
            }
            return identifiers
        }

        static func tokenStrings(of special: SpecialTokens, tokens: [String]) -> [String: String] {
            var strings: [String: String] = [:]
            func bind(_ name: String, _ identifier: Int?) {
                guard let identifier, tokens.indices.contains(identifier) else { return }
                strings[name] = tokens[identifier]
            }
            bind("bos_token", special.beginOfSequence)
            bind("eos_token", special.endOfSequence)
            bind("unk_token", special.unknown)
            bind("pad_token", special.padding)
            return strings
        }
    }

#endif
