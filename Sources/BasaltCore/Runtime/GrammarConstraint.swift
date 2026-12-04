import Synchronization

/// A grammar read one byte at a time, with a value-type state so asking "would this byte be legal" is a copy
/// and a discard.
public protocol ByteGrammar: Sendable {
    associatedtype State: Sendable, Hashable

    var initialState: State { get }

    /// Advances one byte; `nil` if the grammar forbids it here.
    func step(_ state: State, _ byte: UInt8) -> State?

    func isComplete(_ state: State) -> Bool

    /// If `state` is currently inside a JSON RFC 8259 string body (`.body` phase where every complete
    /// non-control, non-`"`, non-`\` UTF-8 character is legal up to `remaining` characters, `Int.max`
    /// when uncapped), returns that remaining character allowance so `GrammarConstraint` can compute
    /// the cold mask via `StringBodyIndex` in <1 ms instead of walking the entire vocabulary trie.
    func jsonStringBodyRemainingCharacters(_ state: State) -> Int?
}

extension ByteGrammar {
    public func jsonStringBodyRemainingCharacters(_: State) -> Int? { nil }

    /// Runs a whole token's bytes through, all-or-nothing — per byte, not per token, because a token can straddle a grammar decision like `":` or `12,`.
    public func consume(_ state: State, _ bytes: [UInt8]) -> State? {
        guard !bytes.isEmpty else { return nil }
        var current = state
        for byte in bytes {
            guard let advanced = step(current, byte) else { return nil }
            current = advanced
        }
        return current
    }
}

extension JSONObjectSchema: ByteGrammar {
    public func isComplete(_ state: State) -> Bool { state.isComplete }
}

/// Which tokens a grammar allows from each state it has been asked about.
///
/// The allowed set is a function of the state alone, and generation revisits states constantly: every byte
/// inside a string is the same state when the length is uncapped, and every structural position recurs. So the
/// mask is computed once per state and reused. The cache is bounded by token count, not entries, because one
/// entry in a string body holds most of a vocabulary; past the bound it is emptied rather than evicted piecemeal,
/// which costs one recompute per live state and no bookkeeping.
/// Compact XGrammar-style bitset mask (Dong et al., MLSys 2025): 1 bit per vocabulary token
/// (19 KiB for a 151,936-token vocabulary) alongside the sparse allowed list, allowing zero-allocation
/// 64-tokens-per-word masking of logits in place.
@usableFromInline
struct CachedTokenMask: Sendable {
    @usableFromInline let allowed: [Int32]
    @usableFromInline let bitset: [UInt64]

    @usableFromInline
    init(allowed: [Int32], vocabularySize: Int) {
        self.allowed = allowed
        let wordCount = (vocabularySize + 63) >> 6
        var words = [UInt64](repeating: 0, count: wordCount)
        words.withUnsafeMutableBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            for token in allowed {
                let idx = Int(token)
                unsafe base[idx &>> 6] |= (UInt64(1) &<< UInt64(idx & 63))
            }
        }
        self.bitset = words
    }
}

@usableFromInline
final class MaskCache<State: Hashable & Sendable>: Sendable {
    /// 4 million token identifiers: 16 MB of `Int32`.
    private static var tokenLimit: Int { 4_000_000 }

    private struct Storage {
        var masks: [State: CachedTokenMask] = [:]
        var tokenCount = 0
    }

    private let storage = Mutex(Storage())

    @usableFromInline init() {}

    /// Not inlinable: the lock and the dictionary are once per mask, and it is `compute`, the trie walk, that
    /// must be compiled where the grammar is known.
    @usableFromInline
    func mask(
        for state: State,
        vocabularySize: Int,
        computing compute: () -> [Int32]
    ) -> CachedTokenMask {
        if let known = storage.withLock({ $0.masks[state] }) { return known }
        // Computed outside the lock: a trie walk is the expensive part, and a second thread asking the same
        // question at worst repeats it once.
        let computed = CachedTokenMask(allowed: compute(), vocabularySize: vocabularySize)
        storage.withLock { storage in
            if storage.tokenCount + computed.allowed.count > Self.tokenLimit {
                storage.masks.removeAll(keepingCapacity: true)
                storage.tokenCount = 0
            }
            if storage.masks.updateValue(computed, forKey: state) == nil {
                storage.tokenCount += computed.allowed.count
            }
        }
        return computed
    }

    @usableFromInline var cachedStateCount: Int { storage.withLock { $0.masks.count } }
}

/// Admits exactly the documents `Grammar` describes.
public struct GrammarConstraint<Grammar: ByteGrammar>: DecodingConstraint {
    @usableFromInline let grammar: Grammar
    @usableFromInline let alphabet: TokenAlphabet
    @usableFromInline var state: Grammar.State
    @usableFromInline let cache = MaskCache<Grammar.State>()

    public init(grammar: Grammar, alphabet: TokenAlphabet) {
        self.grammar = grammar
        self.alphabet = alphabet
        self.state = grammar.initialState
    }

    @inlinable public var isComplete: Bool { grammar.isComplete(state) }

    /// How many distinct grammar states have had a mask computed, for measuring how well the cache is doing.
    @inlinable public var cachedStateCount: Int { cache.cachedStateCount }

    @inlinable
    public func allowedTokens() -> [Int] {
        allowed().map(Int.init)
    }

    @inlinable
    func cachedMask() -> CachedTokenMask? {
        guard !grammar.isComplete(state) else { return nil }
        return cache.mask(for: state, vocabularySize: alphabet.vocabularySize) {
            if let remaining = grammar.jsonStringBodyRemainingCharacters(state) {
                return alphabet.stringBodyIndex.allowedTokens(
                    from: state, remainingCharacters: remaining,
                    under: grammar, spellings: alphabet.spellings)
            }
            return alphabet.trie.allowedTokens(from: state, under: grammar)
        }
    }

    @inlinable
    func allowed() -> [Int32] {
        cachedMask()?.allowed ?? []
    }

    @inlinable
    public func mask(_ logits: inout [Float]) throws(EngineError) {
        guard logits.count == alphabet.vocabularySize else {
            throw EngineError.shapeMismatch(
                expected: [alphabet.vocabularySize], actual: [logits.count])
        }
        guard let cached = cachedMask(), !cached.allowed.isEmpty else {
            throw EngineError.malformedField(
                "the schema constraint admits no token here: no spelling in the alphabet "
                    + "continues the object. A vocabulary missing the characters the schema "
                    + "needs — most often the quote or the brace — is the usual cause")
        }
        // XGrammar zero-allocation 64-bit word mask (Dong et al., MLSys 2025): skips full all-1 words
        // in 1 cycle, floods all-0 words in a contiguous block, and clears forbidden bits via ctz.
        let vocabCount = logits.count
        logits.withUnsafeMutableBufferPointer { lBuf in
            guard let lBase = lBuf.baseAddress else { return }
            cached.bitset.withUnsafeBufferPointer { bBuf in
                guard let bBase = bBuf.baseAddress else { return }
                let fullWords = vocabCount &>> 6
                for w in 0 ..< fullWords {
                    let word = unsafe bBase[w]
                    if word == ~UInt64(0) { continue }
                    let base = w &<< 6
                    if word == 0 {
                        for k in 0 ..< 64 { unsafe lBase[base &+ k] = -.infinity }
                        continue
                    }
                    var forbidden = ~word
                    while forbidden != 0 {
                        unsafe lBase[base &+ forbidden.trailingZeroBitCount] = -.infinity
                        forbidden &= forbidden &- 1
                    }
                }
                let rem = vocabCount & 63
                if rem > 0 {
                    let base = fullWords &<< 6
                    let tailMask = (UInt64(1) &<< UInt64(rem)) &- 1
                    var forbidden = (~(unsafe bBase[fullWords])) & tailMask
                    while forbidden != 0 {
                        unsafe lBase[base &+ forbidden.trailingZeroBitCount] = -.infinity
                        forbidden &= forbidden &- 1
                    }
                }
            }
        }
    }

    @inlinable
    public mutating func advance(to token: Int) throws(EngineError) {
        guard let next = grammar.consume(state, alphabet.spelling(of: token)) else {
            throw EngineError.malformedField(
                "token \(token) is not a legal continuation of the constrained object")
        }
        state = next
    }
}

/// The constraint for one object of required integer properties, as it has always been spelled.
public typealias SchemaConstraint = GrammarConstraint<JSONObjectSchema>

extension GrammarConstraint where Grammar == JSONObjectSchema {
    public init(schema: JSONObjectSchema, alphabet: TokenAlphabet) {
        self.init(grammar: schema, alphabet: alphabet)
    }
}
