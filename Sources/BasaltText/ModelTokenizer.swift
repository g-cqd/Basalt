import BasaltCore
import Foundation
import Hub
import Tokenizers

/// A checkpoint's vocabulary, ready to encode and decode.
///
/// One type for both formats. GGUF keeps its vocabulary inside the weights file
/// and Hugging Face keeps it in sidecar JSON, and the difference ends at
/// construction: everything past it is the same merge table, the same added
/// tokens, the same bytes.
///
/// Encoding goes through `swift-transformers`, decoding does not. That split is
/// deliberate and is where this type earns its existence — see ``TokenPieces``
/// and ``TokenStreamDecoder`` for why the library's own decoder cannot be used
/// for a stream, and ``TextTokenizer/decode(_:skippingControlTokens:)`` for why
/// it cannot be used for an exact round trip either.
public struct ModelTokenizer: TextTokenizer {
    /// The merge engine. A class behind an existential, so this `struct` is a
    /// handle and copying it copies nothing.
    private let encoder: any Tokenizers.Tokenizer

    /// Every token's bytes, which is what decoding actually needs.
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

    /// Builds the tokenizer a loaded checkpoint points at.
    ///
    /// - Throws: ``TokenizerError/noTokenizer`` when the file names none, plus
    ///   whatever the format's own path refuses.
    /// - Complexity: O(*n*) in vocabulary entries and merges.
    public init(weights: ModelWeights) throws(TokenizerError) {
        switch weights.tokenizer {
        case .embedded:
            // The declared model name is re-read from the metadata rather than
            // taken from the reference: the reference says only where to look,
            // and everything else the vocabulary needs is in the header anyway.
            try self.init(ggufMetadata: weights.metadata)
        case .sidecarFile(let path):
            try self.init(
                huggingFaceDirectory: URL(fileURLWithPath: path).deletingLastPathComponent())
        case .absent:
            throw TokenizerError.noTokenizer
        }
    }

    /// Builds a tokenizer from a GGUF header's embedded vocabulary.
    ///
    /// - Complexity: O(*n*) in vocabulary entries and merges.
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
            // Only SentencePiece adds one; a byte-level alphabet spells a space
            // and has no reason to.
            prefixesSpace: vocabulary.model == .sentencePiece && vocabulary.prefixesSpace)
    }

    // MARK: TextTokenizer

    /// - Complexity: O(*n* log *n*) in the text's bytes.
    public func encode(_ text: String, addingSpecialTokens: Bool) -> [Int] {
        encoder.encode(text: text, addSpecialTokens: addingSpecialTokens)
    }

    /// - Complexity: O(*n*) in the token's bytes.
    public func appendBytes(of identifier: Int, to bytes: inout [UInt8]) {
        pieces.appendBytes(of: identifier, to: &bytes)
    }

    public func token(for identifier: Int) -> String? {
        encoder.convertIdToToken(identifier)
    }

    public func identifier(for token: String) -> Int? {
        encoder.convertTokenToId(token)
    }

    // MARK: Construction

    /// - Throws: ``TokenizerError/vocabularyRejected(reason:)``, carrying what
    ///   the tokenizer implementation said.
    static func tokenizer(
        settings: Config, data: Config
    ) throws(TokenizerError) -> any Tokenizers.Tokenizer {
        do {
            // `strict` refuses a `tokenizer_class` the library has no
            // implementation for instead of falling back to plain BPE, which
            // is the same choice this module makes everywhere else: a
            // vocabulary that silently degrades is worse than one that does
            // not load.
            return try AutoTokenizer.from(tokenizerConfig: settings, tokenizerData: data, strict: true)
        } catch {
            throw TokenizerError.vocabularyRejected(reason: String(describing: error))
        }
    }

    /// The ids whose text is one of the strings the ecosystem ends a turn on.
    ///
    /// Needed because a checkpoint routinely *holds* `<|eot_id|>` without
    /// naming it in any `*_token_id` key, and a loop that stops only on the
    /// declared EOS then runs past the end of the model's turn and starts
    /// writing the user's next one.
    ///
    /// The whole vocabulary is scanned, not only the tokens classified as
    /// markup, because a checkpoint can get its own classification wrong:
    /// Gemma 4 types `<eos>` as ordinary text. llama.cpp scans everything for
    /// the same reason.
    ///
    /// - Complexity: O(*n*) in vocabulary entries.
    static func endOfGenerationIdentifiers(in tokens: [String]) -> Set<Int> {
        var identifiers: Set<Int> = []
        for (identifier, token) in tokens.enumerated()
        where SpecialTokens.endOfGenerationTexts.contains(token) {
            identifiers.insert(identifier)
        }
        return identifiers
    }

    /// The names a chat template reads its special tokens by, bound to their
    /// text.
    ///
    /// - Complexity: O(1).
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
