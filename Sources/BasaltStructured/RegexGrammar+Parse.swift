import AemiRegex
import BasaltCore

/// Typed refusal errors for `RegexGrammar(pattern:)`.
public enum RegexGrammarError: Error, Sendable, Equatable {
    case emptyPattern
    case patternTooLong(actual: Int, limit: Int)
    case nestingTooDeep(limit: Int)
    case repetitionTooLarge(actual: Int, limit: Int)
    case syntaxError(position: Int, detail: String)
}

extension RegexGrammar {
    /// Safety caps enforced at the trust boundary before constructing any derivative automaton.
    public static let maxPatternBytes = 4096
    public static let maxNestingDepth = 32
    public static let maxRepetitionCount = 256

    /// Compiles a standard regex pattern string into a linear-time `SymbolicRegex` byte grammar.
    /// Supports alternation (`|`), grouping (`(...)`), character classes (`[a-z]`, `[^...]`), dot (`.`),
    /// shorthands (`\d`, `\w`, `\s`, `\D`, `\W`, `\S`, `\n`, `\r`, `\t`), and quantifiers (`*`, `+`, `?`,
    /// `{n}`, `{n,}`, `{n,m}`). Rejects empty, oversized, overly nested, or malformed patterns cleanly.
    public init(pattern: String) throws(RegexGrammarError) {
        let bytes = Array(pattern.utf8)
        guard !bytes.isEmpty else { throw .emptyPattern }
        guard bytes.count <= Self.maxPatternBytes else {
            throw .patternTooLong(actual: bytes.count, limit: Self.maxPatternBytes)
        }
        var parser = RegexPatternParser(bytes: bytes)
        let ast = try parser.parseWhole()
        self.init(ast)
    }
}

/// Bounded recursive-descent parser producing `AemiRegex.SymbolicRegex` directly over UTF-8 bytes.
private struct RegexPatternParser {
    let bytes: [UInt8]
    var index = 0
    var depth = 0

    mutating func parseWhole() throws(RegexGrammarError) -> SymbolicRegex {
        let expr = try parseAlternation()
        if index < bytes.count {
            throw .syntaxError(position: index, detail: "unexpected trailing '\(UnicodeScalar(bytes[index]))'")
        }
        return expr
    }

    private mutating func parseAlternation() throws(RegexGrammarError) -> SymbolicRegex {
        var result = try parseConcat()
        while peek() == UInt8(ascii: "|") {
            index += 1
            let rhs = try parseConcat()
            result = .union(result, rhs)
        }
        return result
    }

    private mutating func parseConcat() throws(RegexGrammarError) -> SymbolicRegex {
        var parts: [SymbolicRegex] = []
        while let ch = peek(), ch != UInt8(ascii: "|"), ch != UInt8(ascii: ")") {
            parts.append(try parseQuantified())
        }
        guard !parts.isEmpty else { return .epsilon }
        return parts.dropFirst().reduce(parts[0]) { .concat($0, $1) }
    }

    private mutating func parseQuantified() throws(RegexGrammarError) -> SymbolicRegex {
        var atom = try parseAtom()
        while let ch = peek() {
            switch ch {
                case UInt8(ascii: "*"):
                    index += 1
                    atom = .star(atom)
                case UInt8(ascii: "+"):
                    index += 1
                    atom = .concat(atom, .star(atom))
                case UInt8(ascii: "?"):
                    index += 1
                    atom = .union(.epsilon, atom)
                case UInt8(ascii: "{"):
                    atom = try parseBraceQuantifier(atom)
                default:
                    return atom
            }
        }
        return atom
    }

    private mutating func parseBraceQuantifier(
        _ atom: SymbolicRegex
    ) throws(RegexGrammarError) -> SymbolicRegex {
        let openPos = index
        index += 1
        let minVal = try parseNonNegativeInt(at: openPos)
        var maxVal: Int? = minVal
        if peek() == UInt8(ascii: ",") {
            index += 1
            if peek() == UInt8(ascii: "}") {
                maxVal = nil
            } else {
                maxVal = try parseNonNegativeInt(at: index)
            }
        }
        guard peek() == UInt8(ascii: "}") else {
            throw .syntaxError(position: index, detail: "unterminated '{' quantifier")
        }
        index += 1
        let upper = maxVal ?? minVal
        guard minVal <= RegexGrammar.maxRepetitionCount, upper <= RegexGrammar.maxRepetitionCount else {
            throw .repetitionTooLarge(
                actual: Swift.max(minVal, upper), limit: RegexGrammar.maxRepetitionCount)
        }
        if let maxVal, maxVal < minVal {
            throw .syntaxError(position: openPos, detail: "quantifier max < min")
        }
        var acc: SymbolicRegex = .epsilon
        for _ in 0 ..< minVal { acc = acc == .epsilon ? atom : .concat(acc, atom) }
        if let maxVal {
            for _ in minVal ..< maxVal {
                let opt = SymbolicRegex.union(.epsilon, atom)
                acc = acc == .epsilon ? opt : .concat(acc, opt)
            }
        } else {
            let tail = SymbolicRegex.star(atom)
            acc = acc == .epsilon ? tail : .concat(acc, tail)
        }
        return acc
    }

    private mutating func parseNonNegativeInt(at start: Int) throws(RegexGrammarError) -> Int {
        var value = 0
        var digits = 0
        while let ch = peek(), ch >= UInt8(ascii: "0"), ch <= UInt8(ascii: "9") {
            index += 1
            digits += 1
            if value <= RegexGrammar.maxRepetitionCount {
                value = value * 10 + Int(ch - UInt8(ascii: "0"))
            }
        }
        guard digits > 0 else {
            throw .syntaxError(position: start, detail: "expected integer in quantifier")
        }
        return value
    }

    private mutating func parseAtom() throws(RegexGrammarError) -> SymbolicRegex {
        guard let ch = peek() else {
            throw .syntaxError(position: index, detail: "unexpected end of pattern")
        }
        switch ch {
            case UInt8(ascii: "("):
                depth += 1
                guard depth <= RegexGrammar.maxNestingDepth else {
                    throw .nestingTooDeep(limit: RegexGrammar.maxNestingDepth)
                }
                index += 1
                // Support non-capturing `(?:...)` cleanly alongside `(...)`.
                if peek() == UInt8(ascii: "?"), index + 1 < bytes.count, bytes[index + 1] == UInt8(ascii: ":") {
                    index += 2
                }
                let inner = try parseAlternation()
                guard peek() == UInt8(ascii: ")") else {
                    throw .syntaxError(position: index, detail: "unterminated '(' group")
                }
                index += 1
                depth -= 1
                return inner
            case UInt8(ascii: "["):
                return .byteSet(try parseCharacterClass())
            case UInt8(ascii: "."):
                index += 1
                return .byteSet(Self.dotMask)
            case UInt8(ascii: "\\"):
                return .byteSet(try parseEscapeMask())
            case UInt8(ascii: "*"), UInt8(ascii: "+"), UInt8(ascii: "?"), UInt8(ascii: "{"):
                throw .syntaxError(position: index, detail: "quantifier has nothing to repeat")
            default:
                index += 1
                return .byteSet(SymbolicRegex.ByteMask256(byte: ch))
        }
    }

    private mutating func parseCharacterClass() throws(RegexGrammarError) -> SymbolicRegex.ByteMask256 {
        let start = index
        index += 1
        var negated = false
        if peek() == UInt8(ascii: "^") {
            negated = true
            index += 1
        }
        var allowed = [Bool](repeating: false, count: 256)
        var anyItem = false
        while let ch = peek(), ch != UInt8(ascii: "]") || !anyItem {
            anyItem = true
            let itemMask = try parseClassItem()
            for b in 0 ..< 256 where itemMask.contains(UInt8(b)) { allowed[b] = true }
        }
        guard peek() == UInt8(ascii: "]"), anyItem else {
            throw .syntaxError(position: start, detail: "unterminated character class")
        }
        index += 1
        var resultBytes: [UInt8] = []
        resultBytes.reserveCapacity(64)
        for b in 0 ..< 256 where (negated ? !allowed[b] : allowed[b]) {
            resultBytes.append(UInt8(b))
        }
        return SymbolicRegex.ByteMask256(bytes: resultBytes)
    }

    private mutating func parseClassItem() throws(RegexGrammarError) -> SymbolicRegex.ByteMask256 {
        let firstByte: UInt8
        if peek() == UInt8(ascii: "\\") {
            let mask = try parseEscapeMask()
            if peek() != UInt8(ascii: "-") { return mask }
            // Single-byte escaped range endpoint
            guard let single = (0 ..< 256).first(where: { mask.contains(UInt8($0)) }) else { return mask }
            firstByte = UInt8(single)
        } else {
            guard let b = peek() else {
                throw .syntaxError(position: index, detail: "unexpected end inside character class")
            }
            index += 1
            firstByte = b
        }
        if peek() == UInt8(ascii: "-"), index + 1 < bytes.count, bytes[index + 1] != UInt8(ascii: "]") {
            index += 1
            let endByte: UInt8
            if peek() == UInt8(ascii: "\\") {
                let endMask = try parseEscapeMask()
                guard let single = (0 ..< 256).first(where: { endMask.contains(UInt8($0)) }) else {
                    throw .syntaxError(position: index, detail: "character class shorthand cannot end a range")
                }
                endByte = UInt8(single)
            } else {
                endByte = bytes[index]
                index += 1
            }
            guard firstByte <= endByte else {
                throw .syntaxError(position: index, detail: "reversed character range")
            }
            return SymbolicRegex.ByteMask256(bytes: Array(firstByte ... endByte))
        }
        return SymbolicRegex.ByteMask256(byte: firstByte)
    }

    private mutating func parseEscapeMask() throws(RegexGrammarError) -> SymbolicRegex.ByteMask256 {
        index += 1
        guard let esc = peek() else {
            throw .syntaxError(position: index - 1, detail: "trailing backslash")
        }
        index += 1
        switch esc {
            case UInt8(ascii: "d"): return Self.digitMask
            case UInt8(ascii: "D"): return Self.inverted(Self.digitMask)
            case UInt8(ascii: "w"): return Self.wordMask
            case UInt8(ascii: "W"): return Self.inverted(Self.wordMask)
            case UInt8(ascii: "s"): return Self.spaceMask
            case UInt8(ascii: "S"): return Self.inverted(Self.spaceMask)
            case UInt8(ascii: "n"): return SymbolicRegex.ByteMask256(byte: 0x0A)
            case UInt8(ascii: "r"): return SymbolicRegex.ByteMask256(byte: 0x0D)
            case UInt8(ascii: "t"): return SymbolicRegex.ByteMask256(byte: 0x09)
            default: return SymbolicRegex.ByteMask256(byte: esc)
        }
    }

    private func peek() -> UInt8? { index < bytes.count ? bytes[index] : nil }

    private static let digitMask = SymbolicRegex.ByteMask256(bytes: Array(UInt8(ascii: "0") ... UInt8(ascii: "9")))
    private static let wordMask = SymbolicRegex.ByteMask256(
        bytes: Array(UInt8(ascii: "0") ... UInt8(ascii: "9"))
            + Array(UInt8(ascii: "A") ... UInt8(ascii: "Z"))
            + Array(UInt8(ascii: "a") ... UInt8(ascii: "z"))
            + [UInt8(ascii: "_")])
    private static let spaceMask = SymbolicRegex.ByteMask256(bytes: [0x20, 0x09, 0x0A, 0x0D, 0x0C, 0x0B])
    private static let dotMask = inverted(SymbolicRegex.ByteMask256(bytes: [0x0A, 0x0D]))

    private static func inverted(_ mask: SymbolicRegex.ByteMask256) -> SymbolicRegex.ByteMask256 {
        SymbolicRegex.ByteMask256(w0: ~mask.w0, w1: ~mask.w1, w2: ~mask.w2, w3: ~mask.w3)
    }
}
