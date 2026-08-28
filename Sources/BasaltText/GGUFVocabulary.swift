import BasaltCore

struct GGUFVocabulary: Sendable {
    let model: GGUFTokenizerModel

    let preTokenizerName: String

    let tokens: [String]

    let merges: [(String, String)]

    let degenerateMergeCount: Int

    let scores: [Float]?

    let tokenTypes: [GGUFTokenType]

    let beginOfSequence: Int?
    let endOfSequence: Int?
    let padding: Int?
    let unknown: Int?

    let additionalTerminators: Set<Int>

    let prependsBeginOfSequence: Bool
    let appendsEndOfSequence: Bool

    /// `tokenizer.ggml.add_space_prefix`: llama.cpp defaults this true for SentencePiece, Gemma turns it off.
    let prefixesSpace: Bool

    let chatTemplate: String?

    init(metadata: ModelMetadata) throws(TokenizerError) {
        guard let name = metadata[Key.model]?.stringValue else {
            throw TokenizerError.missingVocabulary(key: Key.model)
        }
        model = try GGUFTokenizerModel.named(name)
        preTokenizerName = metadata[Key.pre]?.stringValue ?? GGUFPreTokenizer.defaultName

        guard let tokens = metadata[Key.tokens]?.stringArrayValue else {
            throw TokenizerError.missingVocabulary(key: Key.tokens)
        }
        guard !tokens.isEmpty else {
            throw TokenizerError.malformedVocabulary("\(Key.tokens) is empty")
        }
        self.tokens = tokens

        let split = Self.merges(in: metadata)
        merges = split.merges
        degenerateMergeCount = split.degenerate
        scores = try Self.scores(in: metadata, vocabularySize: tokens.count)
        tokenTypes = try Self.tokenTypes(in: metadata, vocabularySize: tokens.count)

        beginOfSequence = metadata[Key.beginOfSequence]?.intValue
        endOfSequence = metadata[Key.endOfSequence]?.intValue
        padding = metadata[Key.padding]?.intValue
        unknown = metadata[Key.unknown]?.intValue
        additionalTerminators = Set(Key.additionalTerminators.compactMap { metadata[$0]?.intValue })

        // llama.cpp's defaults: SentencePiece begins with BOS and prefixes a space unless stated otherwise; byte-level does neither.
        let isSentencePiece = model == .sentencePiece
        prependsBeginOfSequence =
            metadata[Key.addBeginOfSequence]?.boolValue ?? isSentencePiece
        appendsEndOfSequence = metadata[Key.addEndOfSequence]?.boolValue ?? false
        prefixesSpace = metadata[Key.addSpacePrefix]?.boolValue ?? isSentencePiece

        chatTemplate = metadata[Key.chatTemplate]?.stringValue
    }

    var controlIdentifiers: Set<Int> {
        var identifiers: Set<Int> = []
        for (identifier, type) in tokenTypes.enumerated() where type.isControl {
            identifiers.insert(identifier)
        }
        return identifiers
    }

    var literalIdentifiers: Set<Int> {
        var identifiers: Set<Int> = []
        for (identifier, type) in tokenTypes.enumerated() where type.isLiteral {
            identifiers.insert(identifier)
        }
        return identifiers
    }

    /// Splits on bytes, not `Character`s: Gemma 4's `"▁ह ै"` has a combining vowel sign that Swift joins to the preceding space into one grapheme cluster, so a `Character` search for `" "` finds nothing — llama.cpp splits on the byte, and so does this; the search starts one byte in because a piece may itself be a single space (`"  x"` → `" "` + `"x"`).
    /// An entry with no separator is dropped, not refused: llama.cpp records it as the pair `("", "")`, which can never match anything, so dropping it (rather than refusing a 262,144-entry vocabulary over four bad rows) reproduces the same behavior.
    private static func merges(
        in metadata: ModelMetadata
    ) -> (merges: [(String, String)], degenerate: Int) {
        guard let raw = metadata[Key.merges]?.stringArrayValue else { return ([], 0) }
        var merges: [(String, String)] = []
        merges.reserveCapacity(raw.count)
        var degenerate = 0
        for entry in raw {
            let bytes = entry.utf8
            guard let separator = bytes.dropFirst().firstIndex(of: 0x20) else {
                degenerate += 1
                continue
            }
            merges.append(
                (
                    String(decoding: bytes[..<separator], as: UTF8.self),
                    String(decoding: bytes[bytes.index(after: separator)...], as: UTF8.self)
                ))
        }
        return (merges, degenerate)
    }

    private static func scores(
        in metadata: ModelMetadata, vocabularySize: Int
    ) throws(TokenizerError) -> [Float]? {
        guard let values = metadata[Key.scores]?.arrayValue else { return nil }
        guard values.count == vocabularySize else {
            throw TokenizerError.malformedVocabulary(
                "\(Key.scores) has \(values.count) entries against \(vocabularySize) tokens")
        }
        var scores: [Float] = []
        scores.reserveCapacity(values.count)
        for value in values {
            guard let score = value.floatValue else {
                throw TokenizerError.malformedVocabulary("\(Key.scores) holds a non-number")
            }
            scores.append(score)
        }
        return scores
    }

    private static func tokenTypes(
        in metadata: ModelMetadata, vocabularySize: Int
    ) throws(TokenizerError) -> [GGUFTokenType] {
        guard let raw = metadata[Key.tokenTypes]?.intArrayValue else {
            return Array(repeating: .normal, count: vocabularySize)
        }
        guard raw.count == vocabularySize else {
            throw TokenizerError.malformedVocabulary(
                "\(Key.tokenTypes) has \(raw.count) entries against \(vocabularySize) tokens")
        }
        // Unknown types read as .undefined (treated as text) rather than refused, so one unlabeled slot from a newer converter doesn't reject the whole checkpoint.
        return raw.map { GGUFTokenType(rawValue: Int32(truncatingIfNeeded: $0)) ?? .undefined }
    }

    enum Key {
        static let model = "tokenizer.ggml.model"
        static let pre = "tokenizer.ggml.pre"
        static let tokens = "tokenizer.ggml.tokens"
        static let scores = "tokenizer.ggml.scores"
        static let tokenTypes = "tokenizer.ggml.token_type"
        static let merges = "tokenizer.ggml.merges"
        static let beginOfSequence = "tokenizer.ggml.bos_token_id"
        static let endOfSequence = "tokenizer.ggml.eos_token_id"
        static let padding = "tokenizer.ggml.padding_token_id"
        static let unknown = "tokenizer.ggml.unknown_token_id"
        static let addBeginOfSequence = "tokenizer.ggml.add_bos_token"
        static let addEndOfSequence = "tokenizer.ggml.add_eos_token"
        static let addSpacePrefix = "tokenizer.ggml.add_space_prefix"
        static let chatTemplate = "tokenizer.chat_template"
        static let additionalTerminators = [
            "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id",
            "tokenizer.ggml.eog_token_id",
        ]
    }
}
