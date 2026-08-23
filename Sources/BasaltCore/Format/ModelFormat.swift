import Foundation

/// A reader that turns a file on disk into ``ModelWeights``.
///
/// The second of the engine's two plugin protocols, and deliberately much
/// smaller than the first: a format is a pure function from a path to a common
/// representation, with no state, no capabilities, and no performance
/// character. Everything interesting about a format — how it packs weights,
/// what it calls its hyperparameters — is absorbed by the loader and never
/// reaches the runtime.
///
/// Two-step by design. ``canLoad(at:)`` sniffs cheaply so that a directory of
/// mixed files can be classified without parsing any of them, and ``load(at:)``
/// does the real work. A format that cannot be identified without a full parse
/// should say so by returning `true` broadly and failing in `load`.
public protocol ModelFormat: Sendable {
    /// Short name, used in ``ModelWeights/format`` and in errors.
    static var formatIdentifier: String { get }

    /// Whether this loader believes it can read `url`.
    ///
    /// Must be cheap — a magic-number read or a directory listing — and must
    /// not throw: a file it cannot open is a file it cannot load.
    static func canLoad(at url: URL) -> Bool

    /// Reads the header and maps the data.
    ///
    /// Must not read tensor data. Loading a model is a header operation; the
    /// weights are mapped and faulted on use.
    static func load(at url: URL) throws(EngineError) -> ModelWeights
}

/// Tries every registered format and uses the one that recognises the file.
///
/// The format-blind entry point: a caller with a path gets ``ModelWeights`` and
/// never learns which loader ran. Registration order is the tie-break, so a
/// more specific format should be registered before a more general one.
public struct ModelLoader: Sendable {
    private let formats: [any ModelFormat.Type]

    public init(formats: [any ModelFormat.Type]) {
        self.formats = formats
    }

    /// Loads `url` with the first registered format that recognises it.
    ///
    /// - Throws: ``EngineError/unrecognisedFormat(path:)`` when none does, or
    ///   whatever the matching loader throws. A loader that recognises a file
    ///   and then fails is *not* retried against the others: a truncated GGUF
    ///   is a broken GGUF, not a candidate safetensors, and masking that would
    ///   turn a clear error into a confusing one.
    public func load(at url: URL) throws(EngineError) -> ModelWeights {
        for format in formats where format.canLoad(at: url) {
            return try format.load(at: url)
        }
        throw EngineError.unrecognisedFormat(path: url.path)
    }

    /// Which loader would handle `url`, without loading it.
    public func format(for url: URL) -> String? {
        formats.first { $0.canLoad(at: url) }?.formatIdentifier
    }
}
