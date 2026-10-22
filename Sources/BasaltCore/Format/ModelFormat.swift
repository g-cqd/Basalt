public import Foundation

public protocol ModelFormat: Sendable {
    static var formatIdentifier: String { get }

    /// Must be cheap (a magic-number read or directory listing) — a directory of mixed files needs to be classified without parsing any of them.
    static func canLoad(at url: URL) -> Bool

    /// Must not read tensor data: loading is a header operation, and weights are mapped and faulted on use.
    static func load(at url: URL) throws(EngineError) -> ModelWeights
}

/// Tries every registered format and uses the one that recognises the file. Registration order is the tie-break, so a more specific format should be registered before a more general one.
public struct ModelLoader: Sendable {
    private let formats: [any ModelFormat.Type]

    public init(formats: [any ModelFormat.Type]) {
        self.formats = formats
    }

    public func load(at url: URL) throws(EngineError) -> ModelWeights {
        for format in formats where format.canLoad(at: url) {
            return try format.load(at: url)
        }
        throw EngineError.unrecognisedFormat(path: url.path)
    }

    public func format(for url: URL) -> String? {
        formats.first { $0.canLoad(at: url) }?.formatIdentifier
    }
}
