/// Byte-level automaton for one JSON object shape: required integer keys in a fixed declared order, each within `bounds`; whitespace runs are capped at `whitespaceRun`.
public struct JSONObjectSchema: Sendable, Hashable {
    public let integerProperties: [String]

    public let bounds: ClosedRange<Int>

    public let whitespaceRun: Int

    let keyBytes: [[UInt8]]

    let maximumDigits: Int

    public init(
        integerProperties: [String], bounds: ClosedRange<Int>, whitespaceRun: Int = 4
    ) throws(EngineError) {
        guard !integerProperties.isEmpty else {
            throw EngineError.malformedField("a JSON object constraint needs at least one property")
        }
        guard Set(integerProperties).count == integerProperties.count else {
            throw EngineError.malformedField("duplicate property in \(integerProperties)")
        }
        var bytes: [[UInt8]] = []
        bytes.reserveCapacity(integerProperties.count)
        for property in integerProperties {
            let encoded = Array(property.utf8)
            guard !encoded.isEmpty else {
                throw EngineError.malformedField("a property name may not be empty")
            }
            guard encoded.allSatisfy({ $0 >= 0x20 && $0 != 0x22 && $0 != 0x5C }) else {
                throw EngineError.malformedField(
                    "property \"\(property)\" holds a byte JSON would have to escape")
            }
            bytes.append(encoded)
        }
        self.integerProperties = integerProperties
        self.bounds = bounds
        self.whitespaceRun = Swift.max(whitespaceRun, 0)
        self.keyBytes = bytes
        let widest = Swift.max(bounds.lowerBound.magnitude, bounds.upperBound.magnitude)
        self.maximumDigits = String(widest).count
    }

    /// A value type (not a class): callers test "would this token be legal" by running a copy forward and discarding it.
    public struct State: Sendable, Hashable {
        enum Phase: Sendable, Hashable {
            case start
            case beforeKey(Int)
            case inKey(index: Int, offset: Int)
            case beforeColon(Int)
            case beforeValue(Int)
            case inValue(index: Int, magnitude: Int, digits: Int, negative: Bool)
            case afterValue(Int)
            case done
        }

        var phase: Phase = .start
        var whitespace = 0

        /// True once the object has been closed.
        public var isComplete: Bool {
            if case .done = phase { return true }
            return false
        }
    }

    public var initialState: State { State() }

    /// Advances one byte; `nil` if the grammar forbids it here.
    public func step(_ state: State, _ byte: UInt8) -> State? {
        var next = state
        if Self.isWhitespace(byte), allowsWhitespace(state.phase) {
            guard state.whitespace < whitespaceRun else { return nil }
            next.whitespace += 1
            return next
        }
        next.whitespace = 0

        switch state.phase {
            case .start:
                guard byte == UInt8(ascii: "{") else { return nil }
                next.phase = .beforeKey(0)
            case .beforeKey(let index):
                guard byte == UInt8(ascii: "\""), index < keyBytes.count else { return nil }
                next.phase = .inKey(index: index, offset: 0)
            case .inKey(let index, let offset):
                let key = keyBytes[index]
                if offset < key.count {
                    guard byte == key[offset] else { return nil }
                    next.phase = .inKey(index: index, offset: offset + 1)
                } else {
                    guard byte == UInt8(ascii: "\"") else { return nil }
                    next.phase = .beforeColon(index)
                }
            case .beforeColon(let index):
                guard byte == UInt8(ascii: ":") else { return nil }
                next.phase = .beforeValue(index)
            case .beforeValue(let index):
                if byte == UInt8(ascii: "-") {
                    guard bounds.lowerBound < 0 else { return nil }
                    next.phase = .inValue(index: index, magnitude: 0, digits: 0, negative: true)
                } else {
                    guard let digit = Self.digit(byte), acceptsFirstDigit(digit, negative: false)
                    else { return nil }
                    next.phase = .inValue(index: index, magnitude: digit, digits: 1, negative: false)
                }
            case .inValue(let index, let magnitude, let digits, let negative):
                guard let digit = Self.digit(byte) else {
                    guard digits > 0, let value = signed(magnitude, negative: negative),
                        bounds.contains(value)
                    else { return nil }
                    return step(State(phase: .afterValue(index), whitespace: 0), byte)
                }
                // The digit right after a minus sign is still a "first digit" and gets the same leading-zero rule.
                guard digits > 0 else {
                    guard acceptsFirstDigit(digit, negative: negative) else { return nil }
                    next.phase = .inValue(
                        index: index, magnitude: digit, digits: 1, negative: negative)
                    return next
                }
                // JSON forbids a leading zero on anything but zero itself, so a value that opened with 0 can only end here.
                guard !(digits == 1 && magnitude == 0) else { return nil }
                let (scaled, overflowed) = magnitude.multipliedReportingOverflow(by: 10)
                guard !overflowed else { return nil }
                let extended = scaled + digit
                guard digits < maximumDigits,
                    isExtendable(magnitude: extended, digits: digits + 1, negative: negative)
                else { return nil }
                next.phase = .inValue(
                    index: index, magnitude: extended, digits: digits + 1, negative: negative)
            case .afterValue(let index):
                if byte == UInt8(ascii: ",") {
                    guard index + 1 < keyBytes.count else { return nil }
                    next.phase = .beforeKey(index + 1)
                } else if byte == UInt8(ascii: "}") {
                    // Every property is required, so the object may only close once the last key has a value.
                    guard index + 1 == keyBytes.count else { return nil }
                    next.phase = .done
                } else {
                    return nil
                }
            case .done:
                return nil
        }
        return next
    }

    /// Runs a whole token's bytes through, all-or-nothing — per-byte (not per-token) because a token can straddle a grammar decision like `":` or `12,`.
    public func consume(_ state: State, _ bytes: [UInt8]) -> State? {
        guard !bytes.isEmpty else { return nil }
        var current = state
        for byte in bytes {
            guard let advanced = step(current, byte) else { return nil }
            current = advanced
        }
        return current
    }

    /// A c-digit prefix extended by k more spans [m·10^k, (m+1)·10^k - 1]; true if any k up to the room left overlaps bounds.
    func isExtendable(magnitude: Int, digits: Int, negative: Bool) -> Bool {
        guard magnitude >= 0 else { return false }
        var scale = 1
        var remaining = Swift.max(maximumDigits - digits, 0)
        while true {
            let (low, lowOverflowed) = magnitude.multipliedReportingOverflow(by: scale)
            guard !lowOverflowed else { return false }
            let (high, highOverflowed) = low.addingReportingOverflow(scale - 1)
            guard !highOverflowed else { return false }
            let range = negative ? (-high) ... (-low) : low ... high
            if range.overlaps(bounds) { return true }
            guard remaining > 0, scale <= Int.max / 10 else { return false }
            remaining -= 1
            scale *= 10
        }
    }

    /// Distinct from `isExtendable`: "0" extends to 00...09 (which overlaps bounds like 1...20) but JSON forbids leading zeros, so "0" may only open a value that IS zero.
    private func acceptsFirstDigit(_ digit: Int, negative: Bool) -> Bool {
        guard digit != 0 else { return bounds.contains(0) }
        return isExtendable(magnitude: digit, digits: 1, negative: negative)
    }

    private func signed(_ magnitude: Int, negative: Bool) -> Int? {
        negative ? -magnitude : magnitude
    }

    private func allowsWhitespace(_ phase: State.Phase) -> Bool {
        switch phase {
            case .start, .beforeKey, .beforeColon, .beforeValue, .afterValue: whitespaceRun > 0
            case .inKey, .inValue, .done: false
        }
    }

    private static func isWhitespace(_ byte: UInt8) -> Bool {
        byte == 0x20 || byte == 0x09 || byte == 0x0A || byte == 0x0D
    }

    private static func digit(_ byte: UInt8) -> Int? {
        byte >= UInt8(ascii: "0") && byte <= UInt8(ascii: "9")
            ? Int(byte - UInt8(ascii: "0")) : nil
    }
}
