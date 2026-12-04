/// Precomputed per-token classification for fast cold mask generation inside JSON string bodies
/// (Roadmap 0013 — eliminates the ~136 ms full-trie walk on 128k–256k vocabularies).
///
/// Every token in a `TokenAlphabet` falls into one of two buckets when entering a JSON string body
/// (`.body` phase):
/// 1. **Plain string-body tokens** (`plainStringTokens`): tokens made exclusively of valid RFC 8259
///    string-body bytes (printable ASCII `0x20...0x7F` excluding `"` and `\`, plus complete valid UTF-8
///    multi-byte sequences). For an unbounded string body (`remaining == Int.max`), ALL of these are
///    unconditionally legal! For a `maxLength`-capped string body with `remaining` characters left,
///    every plain token with `charCount <= remaining` is unconditionally legal in a single linear pass
///    over `plainStringTokens` (with zero grammar calls!).
/// 2. **Boundary / special tokens** (`specialStringTokens`): the tiny fraction (~1–3%) of vocabulary
///    tokens containing `"`, `\`, control bytes (`< 0x20`), or incomplete UTF-8 lead/continuation bytes.
///    Only these need to be tested via `grammar.consume(state, spelling)`!
@usableFromInline
struct StringBodyIndex: Sendable {
    /// Tokens made solely of valid complete string-body characters (no `"`, `\`, control bytes, or
    /// split UTF-8 sequences), sorted ascending by token ID.
    @usableFromInline let plainTokens: [Int32]
    /// Code point count of each token in `plainTokens` (matches `JSONGrammar`'s `maxLength` counting).
    @usableFromInline let plainCharCounts: [UInt16]
    /// Remaining non-empty tokens that contain `"`, `\`, control bytes, or split/invalid UTF-8 bytes
    /// (typically <3% of the vocabulary).
    @usableFromInline let specialTokens: [Int32]

    init(spellings: [[UInt8]]) {
        var plain: [Int32] = []
        var counts: [UInt16] = []
        var special: [Int32] = []
        plain.reserveCapacity(spellings.count)
        counts.reserveCapacity(spellings.count)
        special.reserveCapacity(spellings.count / 16)

        for (token, bytes) in spellings.enumerated() where !bytes.isEmpty {
            if let charCount = Self.plainStringCharCount(bytes) {
                plain.append(Int32(token))
                counts.append(UInt16(Swift.min(charCount, Int(UInt16.max))))
            } else {
                special.append(Int32(token))
            }
        }
        self.plainTokens = plain
        self.plainCharCounts = counts
        self.specialTokens = special
    }

    /// Returns the number of Unicode scalar characters if `bytes` consists exclusively of complete,
    /// well-formed RFC 8259 string-body characters (no `"`, `\`, control bytes `< 0x20`, or truncated
    /// / invalid UTF-8 sequences); otherwise `nil`.
    static func plainStringCharCount(_ bytes: [UInt8]) -> Int? {
        var i = 0
        var count = 0
        let n = bytes.count
        while i < n {
            let b = bytes[i]
            if b < 0x80 {
                // Control bytes (< 0x20), quote (0x22), and backslash (0x5C) are not plain body bytes.
                if b < 0x20 || b == 0x22 || b == 0x5C { return nil }
                i += 1
                count += 1
            } else {
                // Validate complete UTF-8 sequence matching RFC 3629 / AemiKernel.
                let needed: Int
                let secondLow: UInt8
                let secondHigh: UInt8
                switch b {
                    case 0xC2 ... 0xDF: (needed, secondLow, secondHigh) = (1, 0x80, 0xBF)
                    case 0xE0: (needed, secondLow, secondHigh) = (2, 0xA0, 0xBF)
                    case 0xE1 ... 0xEC, 0xEE ... 0xEF: (needed, secondLow, secondHigh) = (2, 0x80, 0xBF)
                    case 0xED: (needed, secondLow, secondHigh) = (2, 0x80, 0x9F)
                    case 0xF0: (needed, secondLow, secondHigh) = (3, 0x90, 0xBF)
                    case 0xF1 ... 0xF3: (needed, secondLow, secondHigh) = (3, 0x80, 0xBF)
                    case 0xF4: (needed, secondLow, secondHigh) = (3, 0x80, 0x8F)
                    default: return nil
                }
                guard i + needed < n else { return nil }
                let b1 = bytes[i + 1]
                guard b1 >= secondLow, b1 <= secondHigh else { return nil }
                if needed >= 2 {
                    let b2 = bytes[i + 2]
                    guard b2 >= 0x80, b2 <= 0xBF else { return nil }
                }
                if needed == 3 {
                    let b3 = bytes[i + 3]
                    guard b3 >= 0x80, b3 <= 0xBF else { return nil }
                }
                i += needed + 1
                count += 1
            }
        }
        return count
    }

    /// Computes every token legal in a JSON string body with `remainingCharacters` characters still
    /// permitted (`Int.max` for unbounded strings), ascending by token ID.
    ///
    /// Takes ~0.3 ms on a 128k vocabulary (vs ~136 ms for a full trie walk) and produces the exact
    /// same sorted token list as `TokenTrie.allowedTokens(from:under:)`.
    @inlinable
    func allowedTokens<Grammar: ByteGrammar>(
        from state: Grammar.State,
        remainingCharacters: Int,
        under grammar: Grammar,
        spellings: [[UInt8]]
    ) -> [Int32] {
        let unbounded = remainingCharacters == Int.max
        let cap = UInt16(Swift.min(Swift.max(remainingCharacters, 0), Int(UInt16.max)))
        var result: [Int32] = []
        result.reserveCapacity(unbounded ? plainTokens.count + specialTokens.count / 4 : plainTokens.count / 2)
        // Merge sorted `plainTokens` (filtered by `plainCharCounts <= cap` when bounded) with accepted
        // sorted `specialTokens` in a single O(N) pass — zero sort, zero trie traversal.
        var p = 0
        let pCount = plainTokens.count
        for token in specialTokens where grammar.consume(state, spellings[Int(token)]) != nil {
            while p < pCount, plainTokens[p] < token {
                if unbounded || plainCharCounts[p] <= cap { result.append(plainTokens[p]) }
                p += 1
            }
            result.append(token)
        }
        while p < pCount {
            if unbounded || plainCharCounts[p] <= cap { result.append(plainTokens[p]) }
            p += 1
        }
        return result
    }
}
