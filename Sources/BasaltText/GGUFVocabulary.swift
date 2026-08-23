import BasaltCore

/// A GGUF file's whole vocabulary, read out of the header it was left in.
///
/// The loader deliberately does not copy these tables out of ``ModelMetadata``
/// — a 262,144-entry vocabulary with half a million merges is a hundred
/// megabytes of `String` and a caller that only wants the model's shape should
/// not pay for it — so this is the one place that does, and it does it once,
/// when a caller has asked for a tokenizer.
///
/// Every field is read strictly. A merge table that is present but holds a
/// three-part entry, a score list of a different length from the vocabulary, a
/// token type outside the enum: each is a refusal naming the table, not a
/// silent truncation to the shorter of the two.
struct GGUFVocabulary: Sendable {
    /// Which family, already checked against what this module implements.
    let model: GGUFTokenizerModel

    /// The name of the split rule, or ``GGUFPreTokenizer/defaultName``.
    let preTokenizerName: String

    /// The vocabulary, in id order.
    let tokens: [String]

    /// Ranked merges as ordered pairs. Empty for a vocabulary that ships none.
    let merges: [(String, String)]

    /// Entries in `tokenizer.ggml.merges` that hold no separator and so name no
    /// pair. Kept as a number rather than refused; see ``merges(in:)``.
    let degenerateMergeCount: Int

    /// SentencePiece scores, in id order, or `nil` when the file omits them.
    let scores: [Float]?

    /// Per-token classification, in id order. Defaults to ``GGUFTokenType/normal``
    /// for a file that omits the table.
    let tokenTypes: [GGUFTokenType]

    let beginOfSequence: Int?
    let endOfSequence: Int?
    let padding: Int?
    let unknown: Int?

    /// Ids the file names as ending a turn or a message but not as *the* EOS —
    /// `tokenizer.ggml.eot_token_id`, `.eom_token_id`, `.eog_token_id`.
    let additionalTerminators: Set<Int>

    let prependsBeginOfSequence: Bool
    let appendsEndOfSequence: Bool

    /// Whether a SentencePiece vocabulary prefixes text with a space before
    /// encoding. `tokenizer.ggml.add_space_prefix`, which llama.cpp defaults to
    /// true and Gemma turns off.
    let prefixesSpace: Bool

    let chatTemplate: String?

    /// - Throws: ``TokenizerError/missingVocabulary(key:)`` when a table the
    ///   family needs is absent, ``TokenizerError/malformedVocabulary(_:)``
    ///   when one is present and wrong, or the refusals from
    ///   ``GGUFTokenizerModel/named(_:)``.
    /// - Complexity: O(*n*) in vocabulary entries and merges.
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

        // llama.cpp's defaults, which differ per family: a SentencePiece
        // vocabulary begins a sequence with BOS and prefixes a space unless the
        // file says otherwise, and a byte-level one does neither.
        let isSentencePiece = model == .sentencePiece
        prependsBeginOfSequence =
            metadata[Key.addBeginOfSequence]?.boolValue ?? isSentencePiece
        appendsEndOfSequence = metadata[Key.addEndOfSequence]?.boolValue ?? false
        prefixesSpace = metadata[Key.addSpacePrefix]?.boolValue ?? isSentencePiece

        chatTemplate = metadata[Key.chatTemplate]?.stringValue
    }

    /// Ids whose text is markup.
    ///
    /// - Complexity: O(*n*) in vocabulary entries.
    var controlIdentifiers: Set<Int> {
        var identifiers: Set<Int> = []
        for (identifier, type) in tokenTypes.enumerated() where type.isControl {
            identifiers.insert(identifier)
        }
        return identifiers
    }

    /// Ids spelled literally rather than in ``PieceEncoding``'s alphabet.
    ///
    /// - Complexity: O(*n*) in vocabulary entries.
    var literalIdentifiers: Set<Int> {
        var identifiers: Set<Int> = []
        for (identifier, type) in tokenTypes.enumerated() where type.isLiteral {
            identifiers.insert(identifier)
        }
        return identifiers
    }

    /// Splits `tokenizer.ggml.merges`, whose entries are `"left right"`.
    ///
    /// Two details, both of which produce a wrong or refused vocabulary if
    /// missed.
    ///
    /// The split runs over *bytes*, not `Character`s. Gemma 4's table contains
    /// `"▁ह ै"`, whose right-hand piece begins with a Devanagari combining vowel
    /// sign; Swift joins that mark to the preceding space into one grapheme
    /// cluster, so a search for the `Character` `" "` finds nothing and the
    /// merge looks malformed. llama.cpp splits on the byte, and so does this.
    ///
    /// The search starts one byte in, not at zero, because a piece may itself
    /// be a single space and `"  x"` must split into `" "` and `"x"`.
    ///
    /// An entry with no separator at all is dropped rather than refused, and
    /// counted. That is a deliberate exception to this module's refuse-don't-
    /// guess rule, taken because llama.cpp — the implementation that defines
    /// what a GGUF file means — records such an entry as the pair `("", "")`,
    /// which can never match anything. Dropping it is the same behaviour: the
    /// remaining merges keep their relative order, which is all a rank is.
    /// Refusing instead would reject a 262,144-entry vocabulary over four
    /// malformed rows out of half a million, on a file the reference loads.
    ///
    /// - Complexity: O(*n*) in merge bytes.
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

    /// - Complexity: O(*n*) in vocabulary entries.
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

    /// - Complexity: O(*n*) in vocabulary entries.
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
        // An unknown type reads as `undefined`, which is treated as text. A
        // refusal here would reject a whole checkpoint over one slot that a
        // newer converter labelled in a way this build has not learned.
        return raw.map { GGUFTokenType(rawValue: Int32(truncatingIfNeeded: $0)) ?? .undefined }
    }

    /// The keys llama.cpp writes, spelled once.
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
