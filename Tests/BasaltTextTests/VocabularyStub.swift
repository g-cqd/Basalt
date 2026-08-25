import Testing

@testable import BasaltText

/// A tokenizer built from a literal table of pieces, for the tests that must
/// pin behaviour a real vocabulary can only demonstrate by accident.
///
/// Whether a multi-byte character lands across two tokens in SmolLM2's
/// vocabulary is a property of that vocabulary, not of the decoder, so a test
/// that relies on it is testing the fixture. This lets the split be stated.
struct VocabularyStub: TextTokenizer {
    private let pieces: [[UInt8]]

    let specialTokens: SpecialTokens
    var chatTemplate: ChatTemplate? { nil }
    var vocabularySize: Int { pieces.count }

    /// Stated rather than inherited from the protocol's `false`, so the leading
    /// space rule can be tested without a 500 MB SentencePiece download.
    let prefixesSpace: Bool

    /// - Parameter pieces: The bytes each id stands for, in id order.
    init(pieces: [[UInt8]], control: Set<Int> = [], prefixesSpace: Bool = false) {
        self.pieces = pieces
        self.prefixesSpace = prefixesSpace
        specialTokens = SpecialTokens(control: control)
    }

    /// Splits `text`'s UTF-8 into runs of `size` bytes, so that a scalar
    /// straddles a token boundary by construction.
    init(
        splitting text: String, every size: Int, control: Set<Int> = [],
        prefixesSpace: Bool = false
    ) {
        let bytes = Array(text.utf8)
        var pieces: [[UInt8]] = []
        var index = 0
        while index < bytes.count {
            pieces.append(Array(bytes[index..<Swift.min(index + size, bytes.count)]))
            index += size
        }
        self.init(pieces: pieces, control: control, prefixesSpace: prefixesSpace)
    }

    func encode(_ text: String, addingSpecialTokens: Bool) -> [Int] {
        Array(pieces.indices)
    }

    func appendBytes(of identifier: Int, to bytes: inout [UInt8]) {
        guard pieces.indices.contains(identifier) else { return }
        bytes.append(contentsOf: pieces[identifier])
    }

    func token(for identifier: Int) -> String? {
        guard pieces.indices.contains(identifier) else { return nil }
        return String(decoding: pieces[identifier], as: UTF8.self)
    }

    func identifier(for token: String) -> Int? {
        pieces.firstIndex(of: Array(token.utf8))
    }
}
