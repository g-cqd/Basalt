import BasaltCore
import Foundation
import Hub
import Tokenizers

extension ModelTokenizer {
    /// Builds a tokenizer from a Hugging Face model directory — an MLX export,
    /// a `transformers` checkpoint, a Hub snapshot.
    ///
    /// Four files are read and all but the first are optional:
    /// `tokenizer.json` is the vocabulary; `tokenizer_config.json` carries the
    /// chat template and the special-token *names*; `config.json` and
    /// `generation_config.json` carry the end-of-sequence ids, and are worth
    /// reading because they are the only place a *set* of them appears —
    /// Llama 3.2 declares `[128001, 128008, 128009]` in `config.json` while
    /// `tokenizer_config.json` names one.
    ///
    /// - Throws: ``TokenizerError/missingTokenizerFile(path:)`` when
    ///   `tokenizer.json` is absent, ``TokenizerError/unreadableTokenizerFile(path:reason:)``
    ///   when a file is present and does not parse, and
    ///   ``TokenizerError/unsupportedVocabularyModel(_:)`` for a vocabulary
    ///   that is not a byte-level or SentencePiece BPE.
    /// - Complexity: O(*n*) in the vocabulary's JSON.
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
        for identifier in 0..<vocabularySize {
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
            terminators: Self.terminators(in: directory).union(
                Self.endOfGenerationIdentifiers(in: tokens)),
            control: control,
            // Hugging Face states the framing in the vocabulary's own
            // post-processor rather than as a flag, and `encode` already
            // applies it; these record what happens so a caller building a
            // prompt by hand can match it.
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

    /// How the vocabulary spells bytes, read from the decoder it declares.
    ///
    /// The decoder is the honest signal: a `ByteLevel` stage means the tokens
    /// are in GPT-2's alphabet, and a `ByteFallback` stage means they are
    /// SentencePiece pieces with `<0xNN>` escapes. The pre-tokenizer is not,
    /// because a SentencePiece vocabulary converted by `transformers` carries a
    /// `Metaspace` pre-tokenizer under one setting and none under another.
    ///
    /// - Throws: ``TokenizerError/unsupportedVocabularyModel(_:)`` for a
    ///   decoder naming neither — WordPiece, Unigram — since the byte meaning
    ///   of a token would then be a guess.
    /// - Complexity: O(*n*) in decoder stages.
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

    /// Whether the vocabulary's normalizer puts a space in front of the text.
    ///
    /// Read from the `Prepend` stage rather than assumed from the family: two
    /// SentencePiece checkpoints differ on it — Llama prepends and Gemma does
    /// not — and getting it wrong shifts every decoded string by one space.
    ///
    /// - Complexity: O(*n*) in normalizer stages.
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

    /// One past the largest id in the vocabulary.
    ///
    /// Computed from the ids rather than from the entry count because added
    /// tokens sit above the model's own range — Llama 3.2 has 128,000 merged
    /// tokens and 256 added ones — and a vocabulary sized by counting would
    /// leave every control token without bytes.
    ///
    /// - Complexity: O(*n*) in vocabulary entries.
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

    /// The special-token ids, resolved from the names `tokenizer_config.json`
    /// gives them.
    ///
    /// - Complexity: O(1).
    static func declaredIdentifiers(
        settings: Config, encoder: any Tokenizers.Tokenizer
    ) throws(TokenizerError) -> (
        beginOfSequence: Int?, endOfSequence: Int?, padding: Int?, unknown: Int?
    ) {
        func identifier(_ key: String) -> Int? {
            let value = settings[BinaryDistinctString(key)]
            // The field is a bare string in some exports and an object with a
            // `content` field in others; both spellings are current.
            guard let text = value.string() ?? value["content"].string() else { return nil }
            return encoder.convertTokenToId(text)
        }
        return (
            beginOfSequence: identifier("bos_token"),
            endOfSequence: identifier("eos_token"),
            padding: identifier("pad_token"),
            unknown: identifier("unk_token")
        )
    }

    /// Every end-of-sequence id `config.json` and `generation_config.json`
    /// declare, which is where a *set* of them lives.
    ///
    /// A file that does not parse contributes nothing rather than failing the
    /// load: neither is the vocabulary, and a model whose terminator list is
    /// short still runs.
    ///
    /// - Complexity: O(*n*) in the two files' length.
    static func terminators(in directory: URL) -> Set<Int> {
        var identifiers: Set<Int> = []
        for name in ["config.json", "generation_config.json"] {
            // `try?` flattens the throwing call's own optional, so one binding
            // covers both "the file is not there" and "the file did not parse".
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

    /// The chat template.
    ///
    /// Three shapes, newest first: a `chat_template.jinja` beside the
    /// vocabulary, which is where `transformers` writes templates now that they
    /// have grown into multi-page programs; a string in
    /// `tokenizer_config.json`; and a named list there, in the exports that
    /// ship a tool-calling variant alongside the default.
    ///
    /// - Complexity: O(*n*) in the template's length.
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

    /// - Throws: ``TokenizerError/unreadableTokenizerFile(path:reason:)``.
    static func configuration(at url: URL) throws(TokenizerError) -> Config {
        do {
            return try JSONDecoder().decode(Config.self, from: try Data(contentsOf: url))
        } catch {
            throw TokenizerError.unreadableTokenizerFile(
                path: url.path, reason: String(describing: error))
        }
    }

    /// The configuration at `url`, or `nil` when the file is not there.
    static func optionalConfiguration(at url: URL) throws(TokenizerError) -> Config? {
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        return try configuration(at: url)
    }
}
