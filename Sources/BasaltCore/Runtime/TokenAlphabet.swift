/// What each token identifier spells, and an index from first byte to the
/// tokens that begin with it.
///
/// **This is the seam between an engine that works in token identifiers and a
/// constraint that works in characters.** Everything else in this package treats
/// a token as an opaque integer; a grammar cannot. Rather than give the runtime a
/// tokenizer — which would drag a vocabulary, a merge table and a normalisation
/// scheme into a package whose whole point is that it does arithmetic — the
/// caller supplies the spellings it already has, and the constraint sees nothing
/// else about text.
///
/// **Why the first-byte index is not an optimisation.** A constraint has to
/// decide, at every step, which of 49152 or 128256 tokens may come next. Testing
/// each one against the grammar is a quarter of a million byte comparisons per
/// token, which at a 3.7 ms decode budget is not affordable. But a JSON object
/// admits only a handful of *characters* at any point — after `{` there is `"`
/// and whitespace and nothing else — so the tokens worth testing are the ones
/// starting with one of those, and the index turns the scan into a lookup. The
/// saving is three to four orders of magnitude and it is what makes constrained
/// decoding free rather than dominant.
///
/// ### Tokens with no spelling
/// A control token — `<|im_end|>`, a padding token, a byte-fallback token a
/// caller chose not to describe — is simply absent from `spellings`. It is then
/// never allowed by any constraint, which is the behaviour that matters: a
/// constrained run cannot end early by emitting an end-of-turn token in the
/// middle of the object it was asked for.
public struct TokenAlphabet: Sendable {
    /// Entries, one per identifier. Empty means the token has no spelling and
    /// can never satisfy a constraint.
    private let spellings: [[UInt8]]

    /// Identifiers grouped by their first byte, so a constraint that admits
    /// three characters tests three buckets rather than the whole vocabulary.
    private let byFirstByte: [[Int]]

    /// How many identifiers exist, spelled or not.
    public let vocabularySize: Int

    /// - Parameters:
    ///   - spellings: the bytes each identifier stands for. Identifiers outside
    ///     `0 ..< vocabularySize` are refused rather than dropped, because a
    ///     caller whose vocabulary and whose model disagree about the token
    ///     count has a bug that would otherwise surface as a constraint that
    ///     silently forbids the tail of the vocabulary.
    ///   - vocabularySize: the model's token count.
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` for an
    ///   identifier outside the vocabulary, or
    ///   ``EngineError/invalidShape(dimensions:)`` for a non-positive size.
    /// - Complexity: O(*vocabulary* + *total spelling bytes*).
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
        self.vocabularySize = vocabularySize
    }

    /// Convenience for a caller whose spellings are already `String`s.
    ///
    /// UTF-8 is the only encoding here: a token's spelling is bytes, and a
    /// grammar that matched on `Character` would disagree with the model about
    /// where a token ends whenever a token is half of a code point — which is
    /// routine in byte-level BPE.
    public init(strings: [Int: String], vocabularySize: Int) throws(EngineError) {
        try self.init(
            spellings: strings.mapValues { Array($0.utf8) }, vocabularySize: vocabularySize)
    }

    /// The bytes `token` spells, empty when it has none.
    ///
    /// - Complexity: O(1).
    public func spelling(of token: Int) -> [UInt8] {
        token >= 0 && token < spellings.count ? spellings[token] : []
    }

    /// Every identifier whose spelling begins with `byte`, in ascending order.
    ///
    /// - Complexity: O(1) to obtain.
    public func tokens(startingWith byte: UInt8) -> [Int] {
        byFirstByte[Int(byte)]
    }

    /// How many identifiers have a spelling at all.
    public var spelledCount: Int {
        spellings.reduce(0) { $0 + ($1.isEmpty ? 0 : 1) }
    }
}
