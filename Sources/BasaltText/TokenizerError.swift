/// Every way the text layer can refuse.
///
/// Separate from ``BasaltCore/EngineError`` on purpose, and the separation is
/// the same argument that puts this module outside ``BasaltCore``: tokenisation
/// is the one part of the engine with a third-party dependency, and folding its
/// vocabulary of failures into the core would make the core name concepts —
/// merge tables, Jinja, byte fallback — that nothing in it can act on. The two
/// error types also fail at different moments. An ``EngineError`` arrives while
/// a caller is driving generation; every case here arrives while it is *choosing
/// a model*, and the reaction is to pick another one or ship a vocabulary.
///
/// Refusal is preferred to a guess throughout. A tokenizer that is subtly wrong
/// still returns plausible ids, still decodes to plausible words, and produces a
/// model that is quietly worse forever; there is no downstream check that
/// notices. So an unrecognised vocabulary model or an unrecognised pre-tokenizer
/// is named and refused rather than approximated by the nearest one that parses.
public enum TokenizerError: Error, Sendable, Hashable {
    // MARK: Vocabulary

    /// The file declares a tokenizer this module does not implement, named as
    /// the file spells it — GGUF's `bert`, `rwkv`, `t5`, `none`.
    case unsupportedVocabularyModel(String)

    /// The file declares a byte-level BPE whose *pre-tokenizer* is unknown to
    /// this module, named as the file spells it.
    ///
    /// Its own case rather than folded into
    /// ``unsupportedVocabularyModel(_:)`` because it is the failure most likely
    /// to be fixed by one line: GGUF stores only a name for the regular
    /// expression that splits text before merging, and two vocabularies with
    /// identical tokens and merges produce different ids under different
    /// splits. Guessing the split is exactly the silent kind of wrong.
    case unsupportedPreTokenizer(String)

    /// A key the vocabulary cannot be built without is absent from the header.
    case missingVocabulary(key: String)

    /// A vocabulary table is present but does not hold what it must — a merge
    /// that is not a pair, a score list of the wrong length, a token outside
    /// the alphabet its encoding promises.
    case malformedVocabulary(String)

    // MARK: Sidecar files

    /// A Hugging Face tokenizer directory is missing a file it needs.
    case missingTokenizerFile(path: String)

    /// A tokenizer file could not be read or does not parse.
    case unreadableTokenizerFile(path: String, reason: String)

    /// The model file says nothing about a tokenizer, so there is nothing to
    /// build. Legal — a raw weights dump still loads — and the caller must
    /// supply a vocabulary before generating text.
    case noTokenizer

    // MARK: Chat templates

    /// The model ships no chat template, so a conversation cannot be rendered
    /// without the caller supplying one.
    case noChatTemplate

    /// The template is not valid Jinja, or failed while rendering.
    case chatTemplateFailed(reason: String)

    // MARK: Backend

    /// The vocabulary parsed but the tokenizer implementation refused it,
    /// carrying whatever it said.
    ///
    /// A catch-all only in the sense that the underlying library throws an
    /// untyped error; it is not a fallback for cases above, which are all
    /// detected here before the vocabulary is handed over.
    case vocabularyRejected(reason: String)
}
