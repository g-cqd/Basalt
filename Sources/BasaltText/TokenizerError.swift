public enum TokenizerError: Error, Sendable, Hashable {
    case unsupportedVocabularyModel(String)

    case unsupportedPreTokenizer(String)

    case missingVocabulary(key: String)

    case malformedVocabulary(String)

    case missingTokenizerFile(path: String)

    case unreadableTokenizerFile(path: String, reason: String)

    case noTokenizer

    case noChatTemplate

    case chatTemplateFailed(reason: String)

    /// Not a fallback for the cases above (all detected before the vocabulary is handed over) — only fires because the underlying library throws an untyped error.
    case vocabularyRejected(reason: String)
}
