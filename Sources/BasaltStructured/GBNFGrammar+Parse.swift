/// Bounded recursive-descent parser for llama.cpp GBNF grammar files (`root ::= ...`).
struct GBNFParser {
    private let bytes: [UInt8]
    private var pos = 0
    private var line = 1
    private var nameToID: [String: Int] = [:]
    private var defined: Set<Int> = []
    private var productions: [GBNFGrammar.Production] = []
    private var anonCounter = 0

    init(source: String) {
        self.bytes = Array(source.utf8)
    }

    mutating func parse() throws(GBNFGrammarError) -> (root: Int, productions: [GBNFGrammar.Production]) {
        while true {
            skipSpaceAndComments(newlines: true)
            if pos >= bytes.count { break }
            let name = try parseRuleName()
            skipSpaceAndComments(newlines: false)
            guard match("::=") else {
                throw .syntaxError(line: line, detail: "expected '::=' after rule '\(name)'")
            }
            let id = try internRule(name)
            let alts = try parseAlternatives(inGroup: false)
            if defined.contains(id) {
                productions[id] = GBNFGrammar.Production(alternatives: productions[id].alternatives + alts)
            } else {
                productions[id] = GBNFGrammar.Production(alternatives: alts)
                defined.insert(id)
            }
        }
        guard let root = nameToID["root"], defined.contains(root) else {
            throw .missingRootRule
        }
        for (name, id) in nameToID where !defined.contains(id) {
            throw .undefinedRule(name)
        }
        return (root, productions)
    }

    private mutating func internRule(_ name: String) throws(GBNFGrammarError) -> Int {
        if let existing = nameToID[name] { return existing }
        guard productions.count < GBNFGrammar.maxRuleCount else {
            throw .tooManyRules(limit: GBNFGrammar.maxRuleCount)
        }
        let id = productions.count
        nameToID[name] = id
        productions.append(GBNFGrammar.Production(alternatives: []))
        return id
    }

    private mutating func makeAnonymousRule(
        alternatives: [[GBNFGrammar.Element]]
    ) throws(GBNFGrammarError) -> Int {
        anonCounter += 1
        let id = try internRule("__gbnf_\(anonCounter)")
        productions[id] = GBNFGrammar.Production(alternatives: alternatives)
        defined.insert(id)
        return id
    }

    private mutating func parseAlternatives(
        inGroup: Bool
    ) throws(GBNFGrammarError) -> [[GBNFGrammar.Element]] {
        var alts: [[GBNFGrammar.Element]] = [try parseSequence(inGroup: inGroup)]
        while true {
            skipSpaceAndComments(newlines: inGroup)
            guard peek() == UInt8(ascii: "|") else {
                break
            }
            advance()
            alts.append(try parseSequence(inGroup: inGroup))
        }
        return alts
    }

    private mutating func parseSequence(inGroup: Bool) throws(GBNFGrammarError) -> [GBNFGrammar.Element] {
        var seq: [GBNFGrammar.Element] = []
        while true {
            skipSpaceAndComments(newlines: inGroup)
            guard let ch = peek() else { break }
            if ch == UInt8(ascii: "|") { break }
            if inGroup && ch == UInt8(ascii: ")") { break }
            if !inGroup && (ch == UInt8(ascii: "\n") || ch == UInt8(ascii: "\r")) {
                // Newline ends a rule unless the next non-blank line starts with `|`.
                let savedPos = pos
                let savedLine = line
                skipSpaceAndComments(newlines: true)
                if peek() == UInt8(ascii: "|") {
                    break
                }
                pos = savedPos
                line = savedLine
                break
            }
            if !inGroup, isRuleStartAhead() { break }
            seq.append(contentsOf: try parseQuantified())
        }
        return seq
    }

    private mutating func parseQuantified() throws(GBNFGrammarError) -> [GBNFGrammar.Element] {
        let atom = try parseAtom()
        guard let ch = peek() else { return atom }
        switch ch {
            case UInt8(ascii: "?"):
                advance()
                let id = try makeAnonymousRule(alternatives: [[], atom])
                return [.rule(id)]
            case UInt8(ascii: "*"):
                advance()
                let id = try makeAnonymousRule(alternatives: [])
                productions[id] = GBNFGrammar.Production(alternatives: [[], atom + [.rule(id)]])
                return [.rule(id)]
            case UInt8(ascii: "+"):
                advance()
                let id = try makeAnonymousRule(alternatives: [])
                productions[id] = GBNFGrammar.Production(alternatives: [atom, atom + [.rule(id)]])
                return [.rule(id)]
            case UInt8(ascii: "{"):
                return try parseBraceRepeat(atom)
            default:
                return atom
        }
    }

    private mutating func parseBraceRepeat(
        _ atom: [GBNFGrammar.Element]
    ) throws(GBNFGrammarError) -> [GBNFGrammar.Element] {
        advance()  // '{'
        let minCount = try parseUnsigned()
        var maxCount: Int? = minCount
        if peek() == UInt8(ascii: ",") {
            advance()
            maxCount = peek() == UInt8(ascii: "}") ? nil : try parseUnsigned()
        }
        guard peek() == UInt8(ascii: "}") else {
            throw .syntaxError(line: line, detail: "unterminated '{' quantifier")
        }
        advance()
        let upper = maxCount ?? minCount
        guard minCount <= 64, upper <= 64, maxCount.map({ $0 >= minCount }) ?? true else {
            throw .syntaxError(line: line, detail: "invalid repetition bounds")
        }
        var out: [GBNFGrammar.Element] = []
        for _ in 0 ..< minCount { out.append(contentsOf: atom) }
        if let maxCount {
            if maxCount > minCount {
                let opt = try makeAnonymousRule(alternatives: [[], atom])
                for _ in minCount ..< maxCount { out.append(.rule(opt)) }
            }
        } else {
            let star = try makeAnonymousRule(alternatives: [])
            productions[star] = GBNFGrammar.Production(alternatives: [[], atom + [.rule(star)]])
            out.append(.rule(star))
        }
        return out
    }

    private mutating func parseAtom() throws(GBNFGrammarError) -> [GBNFGrammar.Element] {
        guard let ch = peek() else {
            throw .syntaxError(line: line, detail: "unexpected end of grammar")
        }
        switch ch {
            case UInt8(ascii: "\""):
                return try parseLiteral()
            case UInt8(ascii: "["):
                return [.byteSet(try parseCharClass())]
            case UInt8(ascii: "("):
                advance()
                let alts = try parseAlternatives(inGroup: true)
                skipSpaceAndComments(newlines: true)
                guard peek() == UInt8(ascii: ")") else {
                    throw .syntaxError(line: line, detail: "unterminated '(' group")
                }
                advance()
                let id = try makeAnonymousRule(alternatives: alts)
                return [.rule(id)]
            case UInt8(ascii: "."):
                advance()
                return [.byteSet(GBNFGrammar.ByteMask(bytes: [0x0A, 0x0D]).inverted)]
            default:
                let name = try parseRuleName()
                return [.rule(try internRule(name))]
        }
    }
}

extension GBNFParser {
    private mutating func parseLiteral() throws(GBNFGrammarError) -> [GBNFGrammar.Element] {
        advance()  // '"'
        var elements: [GBNFGrammar.Element] = []
        while let ch = peek(), ch != UInt8(ascii: "\"") {
            let byte = try parseEscapedByte()
            elements.append(.byteSet(GBNFGrammar.ByteMask(byte: byte)))
        }
        guard peek() == UInt8(ascii: "\"") else {
            throw .syntaxError(line: line, detail: "unterminated string literal")
        }
        advance()
        return elements
    }

    private mutating func parseCharClass() throws(GBNFGrammarError) -> GBNFGrammar.ByteMask {
        advance()  // '['
        var negated = false
        if peek() == UInt8(ascii: "^") {
            negated = true
            advance()
        }
        var allowed = [Bool](repeating: false, count: 256)
        var any = false
        while let ch = peek(), ch != UInt8(ascii: "]") || !any {
            any = true
            let start = try parseEscapedByte()
            if peek() == UInt8(ascii: "-"), pos + 1 < bytes.count, bytes[pos + 1] != UInt8(ascii: "]") {
                advance()
                let end = try parseEscapedByte()
                guard start <= end else {
                    throw .syntaxError(line: line, detail: "reversed range in character class")
                }
                for b in Int(start) ... Int(end) { allowed[b] = true }
            } else {
                allowed[Int(start)] = true
            }
        }
        guard peek() == UInt8(ascii: "]"), any else {
            throw .syntaxError(line: line, detail: "unterminated character class")
        }
        advance()
        let selected = (0 ..< 256).compactMap { (negated ? !allowed[$0] : allowed[$0]) ? UInt8($0) : nil }
        return GBNFGrammar.ByteMask(bytes: selected)
    }

    private mutating func parseEscapedByte() throws(GBNFGrammarError) -> UInt8 {
        guard let ch = peek() else {
            throw .syntaxError(line: line, detail: "unexpected end of input")
        }
        advance()
        guard ch == UInt8(ascii: "\\") else { return ch }
        guard let esc = peek() else {
            throw .syntaxError(line: line, detail: "trailing backslash")
        }
        advance()
        switch esc {
            case UInt8(ascii: "n"): return 0x0A
            case UInt8(ascii: "r"): return 0x0D
            case UInt8(ascii: "t"): return 0x09
            case UInt8(ascii: "x"):
                guard pos + 1 < bytes.count,
                    let hex = UInt8(String(decoding: bytes[pos ..< pos + 2], as: UTF8.self), radix: 16)
                else {
                    throw .syntaxError(line: line, detail: "invalid \\xHH hex escape")
                }
                pos += 2
                return hex
            default: return esc
        }
    }

    private mutating func parseRuleName() throws(GBNFGrammarError) -> String {
        let start = pos
        while let ch = peek(), Self.isIdent(ch) { advance() }
        guard pos > start else {
            throw .syntaxError(line: line, detail: "expected rule name")
        }
        return String(decoding: bytes[start ..< pos], as: UTF8.self)
    }

    private mutating func parseUnsigned() throws(GBNFGrammarError) -> Int {
        let start = pos
        var value = 0
        while let ch = peek(), ch >= UInt8(ascii: "0"), ch <= UInt8(ascii: "9") {
            advance()
            if value < 1000 { value = value * 10 + Int(ch - UInt8(ascii: "0")) }
        }
        guard pos > start else { throw .syntaxError(line: line, detail: "expected integer") }
        return value
    }

    private func isRuleStartAhead() -> Bool {
        var i = pos
        while i < bytes.count, Self.isIdent(bytes[i]) { i += 1 }
        guard i > pos else { return false }
        while i < bytes.count, bytes[i] == UInt8(ascii: " ") || bytes[i] == UInt8(ascii: "\t") { i += 1 }
        return i + 2 < bytes.count && bytes[i] == UInt8(ascii: ":") && bytes[i + 1] == UInt8(ascii: ":")
            && bytes[i + 2] == UInt8(ascii: "=")
    }

    private mutating func skipSpaceAndComments(newlines: Bool) {
        while let ch = peek() {
            if ch == UInt8(ascii: " ") || ch == UInt8(ascii: "\t") {
                advance()
            } else if newlines && (ch == UInt8(ascii: "\n") || ch == UInt8(ascii: "\r")) {
                advance()
            } else if ch == UInt8(ascii: "#") {
                while let c = peek(), c != UInt8(ascii: "\n") { advance() }
            } else {
                break
            }
        }
    }

    private mutating func match(_ literal: String) -> Bool {
        let target = Array(literal.utf8)
        guard pos + target.count <= bytes.count else { return false }
        for i in target.indices where bytes[pos + i] != target[i] { return false }
        pos += target.count
        return true
    }

    private func peek() -> UInt8? { pos < bytes.count ? bytes[pos] : nil }
    private mutating func advance() {
        if pos < bytes.count {
            if bytes[pos] == UInt8(ascii: "\n") { line += 1 }
            pos += 1
        }
    }

    private static func isIdent(_ b: UInt8) -> Bool {
        (b >= UInt8(ascii: "a") && b <= UInt8(ascii: "z"))
            || (b >= UInt8(ascii: "A") && b <= UInt8(ascii: "Z"))
            || (b >= UInt8(ascii: "0") && b <= UInt8(ascii: "9"))
            || b == UInt8(ascii: "-") || b == UInt8(ascii: "_")
    }
}
