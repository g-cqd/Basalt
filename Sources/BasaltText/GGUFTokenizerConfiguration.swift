import Hub

/// Turns a GGUF vocabulary into the pair of configurations a Hugging Face
/// tokenizer is built from.
///
/// GGUF and `tokenizer.json` hold the same information in different shapes, and
/// this is the translation: tokens and merges become a `BPE` model, the
/// per-token classification becomes the added-token list, the family decides
/// the normalizer and decoder, and `tokenizer.ggml.pre` decides the split.
///
/// Synthesising a `tokenizer.json` rather than porting a BPE encoder is the
/// whole reason a GGUF file can be tokenised exactly. The pieces that are easy
/// to get subtly wrong — merge ranking, added-token precedence over merges,
/// byte fallback, the metaspace prepend — are then the same code that runs for
/// a Hugging Face checkpoint, and are exercised by the same tests.
enum GGUFTokenizerConfiguration {
    /// - Returns: The `tokenizer_config.json` and `tokenizer.json` equivalents.
    /// - Throws: The refusals from ``GGUFPreTokenizer/configuration(named:)``,
    ///   and ``TokenizerError/missingVocabulary(key:)`` when a SentencePiece
    ///   vocabulary carries neither merges nor scores and so cannot be encoded
    ///   at all.
    /// - Complexity: O(*n*) in vocabulary entries and merges, plus the merge
    ///   derivation when one is needed.
    static func configurations(
        for vocabulary: GGUFVocabulary
    ) throws(TokenizerError) -> (settings: Config, data: Config) {
        (settings: settings(for: vocabulary), data: try data(for: vocabulary))
    }

    /// The `tokenizer_config.json` equivalent.
    private static func settings(for vocabulary: GGUFVocabulary) -> Config {
        var fields: [BinaryDistinctString: Config] = [
            // Three classes for three behaviours, and the choice is load-bearing
            // rather than cosmetic. `LlamaTokenizer` selects a subclass that
            // discards the declared normalizer and forces a `Metaspace`
            // pre-tokenizer which *always* prepends `▁` — right for Llama and
            // Mistral, and wrong for Gemma, which sets `add_space_prefix` false
            // and would otherwise get a space in front of every string it ever
            // decoded. So a SentencePiece vocabulary that does not prefix a
            // space takes the plain class and keeps the normalizer stated here.
            "tokenizer_class": Config(Self.tokenizerClass(for: vocabulary)),
            // The vocabulary is authoritative and the text is not to be
            // improved on the way out. See ``TextTokenizer/decode(_:skippingControlTokens:)``.
            "clean_up_tokenization_spaces": Config(false),
            "add_bos_token": Config(vocabulary.prependsBeginOfSequence),
            "add_eos_token": Config(vocabulary.appendsEndOfSequence),
            // llama.cpp's SentencePiece path is `legacy: false`, which is what
            // makes the metaspace prepend happen once at the front of the text
            // rather than once per pre-token.
            "legacy": Config(false),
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
            vocab[BinaryDistinctString(token)] = Config(identifier)
            let type = vocabulary.tokenTypes[identifier]
            guard type.isLiteral, type != .unused else { continue }
            addedTokens.append(
                Config([
                    "id": Config(identifier),
                    "content": Config(token),
                    // Added tokens are matched before anything is split or
                    // merged, which is what stops `<|im_start|>` being spelled
                    // out of its parts, and what makes text that *contains*
                    // those characters still round-trip.
                    "special": Config(type.isControl),
                    "lstrip": Config(false),
                    "rstrip": Config(false),
                    "normalized": Config(false),
                ]))
        }

        var model: [BinaryDistinctString: Config] = [
            "type": "BPE",
            "merges": Config(try merges(for: vocabulary).map { Config([Config($0.0), Config($0.1)]) }),
            "vocab": Config(vocab),
            "byte_fallback": Config(vocabulary.model == .sentencePiece),
            "fuse_unk": Config(vocabulary.model == .sentencePiece),
            "ignore_merges": Config(false),
        ]
        if let unknown = vocabulary.unknown, vocabulary.tokens.indices.contains(unknown) {
            model["unk_token"] = Config(vocabulary.tokens[unknown])
        }

        var fields: [BinaryDistinctString: Config] = [
            "version": "1.0",
            "added_tokens": Config(addedTokens),
            "model": Config(model),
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

    /// The merge table, shipped or recovered.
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

    /// SentencePiece's normalizer: spaces become `▁`, and the text gets one in
    /// front unless the checkpoint turned that off.
    private static func sentencePieceNormalizer(prefixingSpace: Bool) -> Config {
        var stages: [Config] = []
        if prefixingSpace {
            stages.append(Config(["type": "Prepend", "prepend": Config(String(metaspace))]))
        }
        stages.append(
            Config([
                "type": "Replace",
                "pattern": Config(["String": " "]),
                "content": Config(String(metaspace)),
            ]))
        return Config(["type": "Sequence", "normalizers": Config(stages)])
    }

    /// The inverse: `▁` back to a space, `<0xNN>` back to bytes, and the
    /// prepended space taken off the front again.
    private static func sentencePieceDecoder(strippingPrefix: Bool) -> Config {
        var stages: [Config] = [
            Config([
                "type": "Replace",
                "pattern": Config(["String": Config(String(metaspace))]),
                "content": " ",
            ]),
            Config(["type": "ByteFallback"]),
            Config(["type": "Fuse"]),
        ]
        if strippingPrefix {
            stages.append(
                Config(["type": "Strip", "content": " ", "start": Config(1), "stop": Config(0)]))
        }
        return Config(["type": "Sequence", "decoders": Config(stages)])
    }

    private static let metaspace = Character(PieceEncoding.metaspace)
}
