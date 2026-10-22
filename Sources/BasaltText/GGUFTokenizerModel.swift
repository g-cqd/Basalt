/// The tokenizer families GGUF declares under `tokenizer.ggml.model`, and which of them this module implements.
enum GGUFTokenizerModel: Sendable, Hashable {
    case byteLevelBPE

    case sentencePiece

    static func named(_ name: String) throws(TokenizerError) -> Self {
        switch name {
            // "gemma4" is empirical, not spec: its vocabulary is `▁`-spaced with `<0xNN>` byte fallback and ranked merges, i.e. SentencePiece under a newer name; the round-trip suite runs against it.
            case "llama", "gemma4": .sentencePiece
            case "gpt2": .byteLevelBPE
            case "bert": throw .unsupportedVocabularyModel("bert (WordPiece)")
            case "t5": throw .unsupportedVocabularyModel("t5 (Unigram)")
            case "rwkv": throw .unsupportedVocabularyModel("rwkv (trie)")
            case "plamo2": throw .unsupportedVocabularyModel("plamo2 (Aho-Corasick)")
            case "none", "no_vocab": throw .unsupportedVocabularyModel("\(name) (no vocabulary)")
            default: throw .unsupportedVocabularyModel(name)
        }
    }

    var pieceEncoding: PieceEncoding {
        switch self {
            case .byteLevelBPE: .byteLevel
            case .sentencePiece: .sentencePiece
        }
    }
}

/// GGUF's per-token classification (`tokenizer.ggml.token_type`); raw values are llama.cpp's, and an unrecognized one is read as ``undefined`` and treated as ordinary text.
enum GGUFTokenType: Int32, Sendable, Hashable {
    case undefined = 0
    case normal = 1
    case unknown = 2
    case control = 3
    case userDefined = 4
    case unused = 5
    case byte = 6

    var isLiteral: Bool {
        switch self {
            case .control, .userDefined, .unknown, .unused: true
            case .normal, .byte, .undefined: false
        }
    }

    /// `unknown` counts as control: GGUF gives `<unk>` its own type where Hugging Face lists it among special added tokens, and callers stripping markup don't want `<unk>` spelled out mid-sentence.
    var isControl: Bool { self == .control || self == .unknown }
}
