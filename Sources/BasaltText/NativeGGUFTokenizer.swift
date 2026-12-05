#if !HuggingFaceTokenizers
    public import BasaltCore
    import Foundation

    /// A ``TextTokenizer`` backed by Basalt's zero-dependency ``GGUFTokenizer`` and ``TokenPieces``, used when the
    /// `HuggingFaceTokenizers` trait is disabled (so `Basalt` resolves against `swift-crypto` 5.x without pulling
    /// `huggingface/swift-transformers`).
    public struct ModelTokenizer: TextTokenizer {
        private let native: GGUFTokenizer
        private let pieces: TokenPieces
        private let tokens: [String]
        private let tokenToId: [String: Int]

        public let vocabularySize: Int
        public let specialTokens: SpecialTokens
        public let chatTemplate: ChatTemplate?
        public let prefixesSpace: Bool

        public init(weights: ModelWeights) throws(TokenizerError) {
            switch weights.tokenizer {
                case .embedded:
                    try self.init(ggufMetadata: weights.metadata)
                case .sidecarFile:
                    throw TokenizerError.vocabularyRejected(
                        reason: "HuggingFace sidecar tokenizers require the HuggingFaceTokenizers trait")
                case .absent:
                    throw TokenizerError.noTokenizer
            }
        }

        public init(ggufMetadata metadata: ModelMetadata) throws(TokenizerError) {
            let vocabulary = try GGUFVocabulary(metadata: metadata)
            let native: GGUFTokenizer
            do {
                native = try GGUFTokenizer(metadata: metadata)
            } catch {
                throw TokenizerError.vocabularyRejected(reason: String(describing: error))
            }
            let pieces = try TokenPieces(
                tokens: vocabulary.tokens,
                encoding: vocabulary.model.pieceEncoding,
                literals: vocabulary.literalIdentifiers)
            var endOfGeneration: Set<Int> = []
            var tokenToId: [String: Int] = [:]
            tokenToId.reserveCapacity(vocabulary.tokens.count)
            for (identifier, token) in vocabulary.tokens.enumerated() {
                if tokenToId[token] == nil { tokenToId[token] = identifier }
                if SpecialTokens.endOfGenerationTexts.contains(token) { endOfGeneration.insert(identifier) }
            }
            let specialTokens = SpecialTokens(
                beginOfSequence: vocabulary.beginOfSequence,
                endOfSequence: vocabulary.endOfSequence,
                padding: vocabulary.padding,
                unknown: vocabulary.unknown,
                terminators: vocabulary.additionalTerminators.union(endOfGeneration),
                control: vocabulary.controlIdentifiers,
                prependsBeginOfSequence: vocabulary.prependsBeginOfSequence,
                appendsEndOfSequence: vocabulary.appendsEndOfSequence)
            var tokenStrings: [String: String] = [:]
            func bind(_ name: String, _ identifier: Int?) {
                guard let identifier, vocabulary.tokens.indices.contains(identifier) else { return }
                tokenStrings[name] = vocabulary.tokens[identifier]
            }
            bind("bos_token", specialTokens.beginOfSequence)
            bind("eos_token", specialTokens.endOfSequence)
            bind("unk_token", specialTokens.unknown)
            bind("pad_token", specialTokens.padding)
            self.native = native
            self.pieces = pieces
            self.tokens = vocabulary.tokens
            self.tokenToId = tokenToId
            self.vocabularySize = vocabulary.tokens.count
            self.specialTokens = specialTokens
            self.chatTemplate = try vocabulary.chatTemplate.map { source throws(TokenizerError) in
                try ChatTemplate(source: source, tokenStrings: tokenStrings)
            }
            self.prefixesSpace = vocabulary.model == .sentencePiece && vocabulary.prefixesSpace
        }

        public func encode(_ text: String, addingSpecialTokens: Bool) -> [Int] {
            native.encode(text, addBOS: addingSpecialTokens && specialTokens.prependsBeginOfSequence)
        }

        public func appendBytes(of identifier: Int, to bytes: inout [UInt8]) {
            pieces.appendBytes(of: identifier, to: &bytes)
        }

        public func token(for identifier: Int) -> String? {
            tokens.indices.contains(identifier) ? tokens[identifier] : nil
        }

        public func identifier(for token: String) -> Int? {
            tokenToId[token]
        }
    }
#endif
