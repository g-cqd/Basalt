/// The tokenizer families GGUF declares under `tokenizer.ggml.model`, and which
/// of them this module implements.
///
/// A closed enum rather than a string carried around, so that every place that
/// branches on the family is exhaustive and adding one is a compiler error at
/// each. The refused cases are enumerated rather than lumped into a default
/// because naming what a file is — "this is a WordPiece vocabulary, which is
/// not implemented" — is a fixable report, and "unsupported tokenizer" is not.
enum GGUFTokenizerModel: Sendable, Hashable {
    /// Byte-level BPE: GPT-2, Llama 3, Qwen, SmolLM, Falcon. Tokens are spelled
    /// in the byte alphabet, merges are ranked, and there is no unknown token
    /// because the alphabet spells every byte.
    case byteLevelBPE

    /// SentencePiece: Llama 1 and 2, Mistral, Gemma. Tokens use `▁` for a space
    /// and fall back to `<0xNN>` for bytes the vocabulary has no piece for.
    case sentencePiece

    /// Reads `tokenizer.ggml.model`.
    ///
    /// - Throws: ``TokenizerError/unsupportedVocabularyModel(_:)`` for every
    ///   family this module does not implement, naming it as the file spells
    ///   it.
    /// - Complexity: O(1).
    static func named(_ name: String) throws(TokenizerError) -> Self {
        switch name {
        // `gemma4` is here on the evidence of a checkpoint rather than of a
        // specification: its vocabulary is `▁`-spaced with a `<0xNN>` byte
        // range and a ranked merge table, which is a SentencePiece vocabulary
        // under a newer name, and the round-trip suite runs against it.
        case "llama", "gemma4": .sentencePiece
        case "gpt2": .byteLevelBPE
        // Named individually so that a file declaring one gets told what it is
        // rather than that it is not one of two.
        case "bert": throw .unsupportedVocabularyModel("bert (WordPiece)")
        case "t5": throw .unsupportedVocabularyModel("t5 (Unigram)")
        case "rwkv": throw .unsupportedVocabularyModel("rwkv (trie)")
        case "plamo2": throw .unsupportedVocabularyModel("plamo2 (Aho-Corasick)")
        case "none", "no_vocab": throw .unsupportedVocabularyModel("\(name) (no vocabulary)")
        default: throw .unsupportedVocabularyModel(name)
        }
    }

    /// How the vocabulary spells bytes.
    var pieceEncoding: PieceEncoding {
        switch self {
        case .byteLevelBPE: .byteLevel
        case .sentencePiece: .sentencePiece
        }
    }
}

/// GGUF's per-token classification, `tokenizer.ggml.token_type`.
///
/// The values are llama.cpp's and are stored as raw integers in the header, so
/// they are matched on rather than trusted: a file with a type this does not
/// know gets ``undefined`` and is treated as ordinary text, which is the
/// reading that loses the least.
enum GGUFTokenType: Int32, Sendable, Hashable {
    case undefined = 0
    /// Ordinary text.
    case normal = 1
    /// The stand-in for text the vocabulary cannot spell.
    case unknown = 2
    /// Markup: `<s>`, `<|im_start|>`, `<|eot_id|>`. Never produced by merging
    /// text, only by being asked for.
    case control = 3
    /// Added after training — spelled literally, matched literally, but content
    /// rather than markup.
    case userDefined = 4
    /// A slot reserved and never trained.
    case unused = 5
    /// One byte, spelled `<0xNN>`.
    case byte = 6

    /// Whether the token's text is itself rather than an encoding of bytes.
    var isLiteral: Bool {
        switch self {
        case .control, .userDefined, .unknown, .unused: true
        case .normal, .byte, .undefined: false
        }
    }

    /// Whether the token is markup rather than content.
    ///
    /// `unknown` counts. GGUF gives `<unk>` its own type where Hugging Face
    /// simply lists it among the special added tokens, and a caller asking for
    /// text without markup does not want `<unk>` spelled out in the middle of
    /// a sentence.
    var isControl: Bool { self == .control || self == .unknown }
}
