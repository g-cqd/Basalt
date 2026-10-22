import BasaltCore

extension JSONGrammar {
    /// Where a string is: how many characters it holds and what the next byte must be.
    struct StringState: Sendable, Hashable {
        var minimum: Int
        var maximum: Int
        /// Characters so far, as JSON Schema's `maxLength` counts them: a code point, or one escape, is one. Not
        /// counted when neither bound can matter, so the state inside such a string is the same at every byte and a
        /// mask computed for it is reused.
        var length = 0
        var phase = StringPhase.body

        init(minimum: Int, maximum: Int) {
            self.minimum = minimum
            self.maximum = maximum
        }

        var isCounting: Bool { minimum > 0 || maximum != Int.max }
    }

    enum StringPhase: Sendable, Hashable {
        case body
        case escape
        /// Hex digits still owed after `\u`.
        case unicode(remaining: Int)
        /// After `\ud`, whose next digit must be 0 to 7: `\ud800` to `\udfff` are surrogates, and a lone one is
        /// JSON that strict parsers refuse.
        case unicodeAfterD
        /// Continuation bytes still owed, and the range the very next one must fall in.
        case continuation(remaining: Int, low: UInt8, high: UInt8)
    }

    func literalByte(
        _ node: Int, low: Int, high: Int, offset: Int, _ byte: UInt8, _ next: State
    ) -> State? {
        guard case .literal(let alternatives) = nodes[node] else { return nil }
        // The alternatives are sorted and prefix-free, so those sharing a byte at `offset` are contiguous.
        var first: Int?
        var last = low
        for index in low ... high
        where alternatives[index].count > offset && alternatives[index][offset] == byte {
            first = first ?? index
            last = index
        }
        guard let first else { return nil }
        if first == last, alternatives[first].count == offset + 1 { return completed(next) }
        var state = next
        state.mode = .literal(node: node, low: first, high: last, offset: offset + 1)
        return state
    }

    func stringByte(_ string: StringState, _ byte: UInt8, _ next: State) -> State? {
        var state = next
        var string = string
        switch string.phase {
            case .body:
                if byte == UInt8(ascii: "\"") {
                    return string.length >= string.minimum ? completed(next) : nil
                }
                // A character is counted where it opens, so one that has begun can always be finished.
                guard string.length < string.maximum, let phase = Self.bodyPhase(byte) else { return nil }
                if string.isCounting { string.length += 1 }
                string.phase = phase
            case .escape:
                guard let phase = Self.escapePhase(byte) else { return nil }
                string.phase = phase
            case .unicode(let remaining):
                guard Self.isHexDigit(byte) else { return nil }
                if remaining == 4, byte == UInt8(ascii: "d") || byte == UInt8(ascii: "D") {
                    string.phase = .unicodeAfterD
                } else {
                    string.phase = remaining == 1 ? .body : .unicode(remaining: remaining - 1)
                }
            case .unicodeAfterD:
                guard (0x30 ... 0x37).contains(byte) else { return nil }
                string.phase = .unicode(remaining: 2)
            case .continuation(let remaining, let low, let high):
                guard byte >= low, byte <= high else { return nil }
                string.phase =
                    remaining == 1 ? .body : .continuation(remaining: remaining - 1, low: 0x80, high: 0xBF)
        }
        state.mode = .string(string)
        return state
    }

    /// What a byte inside a string body opens: more body, an escape, or a multi-byte character, whose
    /// well-formedness is AemiKernel's (see ``UTF8Prefixes``). Control bytes are refused.
    private static func bodyPhase(_ byte: UInt8) -> StringPhase? {
        switch byte {
            case 0x5C: return .escape
            case 0x00 ..< 0x20: return nil
            case 0x20 ... 0x7F: return .body
            default:
                guard let lead = UTF8Prefixes.leads[Int(byte)] else { return nil }
                return .continuation(remaining: lead.remaining, low: lead.low, high: lead.high)
        }
    }

    private static func escapePhase(_ byte: UInt8) -> StringPhase? {
        switch byte {
            case UInt8(ascii: "\""), UInt8(ascii: "\\"), UInt8(ascii: "/"), UInt8(ascii: "b"),
                UInt8(ascii: "f"), UInt8(ascii: "n"), UInt8(ascii: "r"), UInt8(ascii: "t"):
                .body
            case UInt8(ascii: "u"): .unicode(remaining: 4)
            default: nil
        }
    }

    private static func isHexDigit(_ byte: UInt8) -> Bool {
        (0x30 ... 0x39).contains(byte) || (0x41 ... 0x46).contains(byte) || (0x61 ... 0x66).contains(byte)
    }

    /// A digit extends the integer; anything else ends it, and is then read again as the byte after the value.
    func integerByte(
        _ node: Int, _ progress: BoundedInteger.Progress, _ byte: UInt8, _ next: State
    ) -> State? {
        guard case .integer(let integer) = nodes[node] else { return nil }
        guard let digit = BoundedInteger.digit(byte) else {
            guard integer.isComplete(progress) else { return nil }
            return step(completed(next), byte)
        }
        guard let extended = integer.extend(progress, withDigit: digit) else { return nil }
        var state = next
        state.mode = .integer(node: node, progress: extended)
        return state
    }

    /// The most bytes a number may spell, so a sampler cannot write digits forever.
    static var maximumNumberBytes: Int { 32 }

    func numberByte(_ phase: NumberPhase, _ digits: Int, _ byte: UInt8, _ next: State) -> State? {
        if let advanced = phase.advance(byte) {
            guard digits < Self.maximumNumberBytes else { return nil }
            var state = next
            state.mode = .number(phase: advanced, digits: digits + 1)
            return state
        }
        guard phase.isTerminal else { return nil }
        return step(completed(next), byte)
    }

    /// Where a JSON number is in RFC 8259's grammar.
    enum NumberPhase: Sendable, Hashable {
        case minus, zero, integer, point, fraction, exponentMark, exponentSign
        /// One exponent digit, and two: no third, so no accepted number overflows a double.
        case exponent, exponentTwo

        static func start(_ byte: UInt8) -> NumberPhase? {
            switch byte {
                case UInt8(ascii: "-"): .minus
                case UInt8(ascii: "0"): .zero
                case UInt8(ascii: "1") ... UInt8(ascii: "9"): .integer
                default: nil
            }
        }

        var isTerminal: Bool {
            switch self {
                case .zero, .integer, .fraction, .exponent, .exponentTwo: true
                default: false
            }
        }

        func advance(_ byte: UInt8) -> NumberPhase? {
            let isDigit = BoundedInteger.digit(byte) != nil
            let isExponent = byte == UInt8(ascii: "e") || byte == UInt8(ascii: "E")
            switch self {
                case .minus:
                    return byte == UInt8(ascii: "0") ? .zero : (isDigit ? .integer : nil)
                case .zero:
                    return byte == UInt8(ascii: ".") ? .point : (isExponent ? .exponentMark : nil)
                case .integer:
                    if isDigit { return .integer }
                    return byte == UInt8(ascii: ".") ? .point : (isExponent ? .exponentMark : nil)
                case .point: return isDigit ? .fraction : nil
                case .fraction:
                    return isDigit ? .fraction : (isExponent ? .exponentMark : nil)
                case .exponentMark:
                    if byte == UInt8(ascii: "+") || byte == UInt8(ascii: "-") { return .exponentSign }
                    return isDigit ? .exponent : nil
                case .exponentSign: return isDigit ? .exponent : nil
                case .exponent: return isDigit ? .exponentTwo : nil
                case .exponentTwo: return nil
            }
        }
    }
}
