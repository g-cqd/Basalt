/// Byte-level automaton for one JSON object shape: required integer keys in a fixed declared order, each within `bounds`; whitespace runs are capped at `whitespaceRun`.
public struct JSONObjectSchema: Sendable, Hashable {
    public let integerProperties: [String]

    public let bounds: ClosedRange<Int>

    public let whitespaceRun: Int

    let keyBytes: [[UInt8]]

    private let integer: BoundedInteger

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
        self.integer = BoundedInteger(bounds: bounds)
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

        let phase: State.Phase?
        switch state.phase {
            case .start:
                phase = byte == UInt8(ascii: "{") ? .beforeKey(0) : nil
            case .beforeKey(let index):
                phase =
                    byte == UInt8(ascii: "\"") && index < keyBytes.count
                    ? .inKey(index: index, offset: 0) : nil
            case .inKey(let index, let offset):
                phase = keyPhase(index: index, offset: offset, byte)
            case .beforeColon(let index):
                phase = byte == UInt8(ascii: ":") ? .beforeValue(index) : nil
            case .beforeValue(let index):
                phase = valueStart(index: index, byte)
            case .inValue(let index, let magnitude, let digits, let negative):
                return continueValue(
                    next, index: index, magnitude: magnitude, digits: digits, negative: negative,
                    byte)
            case .afterValue(let index):
                phase = afterValue(index: index, byte)
            case .done:
                phase = nil
        }
        guard let phase else { return nil }
        next.phase = phase
        return next
    }

    private func keyPhase(index: Int, offset: Int, _ byte: UInt8) -> State.Phase? {
        let key = keyBytes[index]
        if offset < key.count {
            return byte == key[offset] ? .inKey(index: index, offset: offset + 1) : nil
        }
        return byte == UInt8(ascii: "\"") ? .beforeColon(index) : nil
    }

    private func valueStart(index: Int, _ byte: UInt8) -> State.Phase? {
        guard let started = integer.start(byte) else { return nil }
        return .inValue(
            index: index, magnitude: started.magnitude, digits: started.digits,
            negative: started.negative)
    }

    /// A digit extends the number; anything else ends it, and is then read again as the first byte after the value.
    private func continueValue(
        _ next: State, index: Int, magnitude: Int, digits: Int, negative: Bool, _ byte: UInt8
    ) -> State? {
        let progress = BoundedInteger.Progress(
            magnitude: magnitude, digits: digits, negative: negative)
        guard let digit = BoundedInteger.digit(byte) else {
            guard integer.isComplete(progress) else { return nil }
            return step(State(phase: .afterValue(index), whitespace: 0), byte)
        }
        guard let extended = integer.extend(progress, withDigit: digit) else { return nil }
        var next = next
        next.phase = .inValue(
            index: index, magnitude: extended.magnitude, digits: extended.digits,
            negative: extended.negative)
        return next
    }

    private func afterValue(index: Int, _ byte: UInt8) -> State.Phase? {
        if byte == UInt8(ascii: ",") {
            return index + 1 < keyBytes.count ? .beforeKey(index + 1) : nil
        }
        // Every property is required, so the object may only close once the last key has a value.
        guard byte == UInt8(ascii: "}"), index + 1 == keyBytes.count else { return nil }
        return .done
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

    private func allowsWhitespace(_ phase: State.Phase) -> Bool {
        switch phase {
            case .start, .beforeKey, .beforeColon, .beforeValue, .afterValue: whitespaceRun > 0
            case .inKey, .inValue, .done: false
        }
    }

    private static func isWhitespace(_ byte: UInt8) -> Bool {
        byte == 0x20 || byte == 0x09 || byte == 0x0A || byte == 0x0D
    }
}
