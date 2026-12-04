/// What each token identifier spells, indexed by first byte since testing every token against a grammar is ~250k byte comparisons per step, unaffordable at a 3.7 ms budget. A token absent from `spellings` is deliberately never allowed by any constraint, so a constrained run can't end early via an undescribed byte-fallback token.
public struct TokenAlphabet: Sendable {
    @usableFromInline let spellings: [[UInt8]]

    private let byFirstByte: [[Int]]

    /// The same spellings as a trie, which is what a grammar walks; built once with the alphabet.
    @usableFromInline let trie: TokenTrie

    /// Precomputed string-body index for sub-millisecond cold masks inside JSON strings (Roadmap 0013).
    @usableFromInline let stringBodyIndex: StringBodyIndex

    public let vocabularySize: Int

    /// Identifiers outside `0..<vocabularySize` are refused (thrown), not silently dropped — otherwise a vocabulary/model mismatch would surface as constraints that silently over-forbid, not as an error.
    public init(spellings: [Int: [UInt8]], vocabularySize: Int) throws(EngineError) {
        guard vocabularySize > 0 else {
            throw EngineError.invalidShape(dimensions: [vocabularySize])
        }
        var table = [[UInt8]](repeating: [], count: vocabularySize)
        var buckets = [[Int]](repeating: [], count: 256)
        for (token, bytes) in spellings.sorted(by: { $0.key < $1.key }) {
            guard token >= 0, token < vocabularySize else {
                throw EngineError.shapeMismatch(expected: [vocabularySize], actual: [token])
            }
            guard let first = bytes.first else { continue }
            table[token] = bytes
            buckets[Int(first)].append(token)
        }
        self.spellings = table
        self.byFirstByte = buckets
        self.trie = TokenTrie(spellings: table)
        self.stringBodyIndex = StringBodyIndex(spellings: table)
        self.vocabularySize = vocabularySize
    }

    /// UTF-8 bytes only, not `Character` — byte-level BPE tokens routinely split a code point in half, so a `Character`-based grammar would disagree with the model about where a token ends.
    public init(strings: [Int: String], vocabularySize: Int) throws(EngineError) {
        try self.init(
            spellings: strings.mapValues { Array($0.utf8) }, vocabularySize: vocabularySize)
    }

    @inlinable public func spelling(of token: Int) -> [UInt8] {
        token >= 0 && token < spellings.count ? spellings[token] : []
    }

    public func tokens(startingWith byte: UInt8) -> [Int] {
        byFirstByte[Int(byte)]
    }

    public var spelledCount: Int {
        spellings.reduce(0) { $0 + ($1.isEmpty ? 0 : 1) }
    }
}
