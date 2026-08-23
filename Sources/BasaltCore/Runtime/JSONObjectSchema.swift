/// A JSON object of named integer properties, all required, all within one
/// range — expressed as a byte-level automaton.
///
/// **Why the runtime has this at all.** A judge asked in prose for a JSON object
/// never produced a usable one against a local model; the same judge given a
/// decoding constraint always did. That is not a prompt-engineering
/// observation — an unconstrained model has a nonzero probability of a stray
/// character at every one of a hundred steps, and a hundred nonzero
/// probabilities compound. Constraining the *sampler* removes the possibility
/// rather than reducing it, which is a different kind of guarantee and the only
/// one worth building a feature on.
///
/// **Why this shape and not JSON Schema.** The shape below is the whole of what
/// the application needs: an object, named integer keys, shared inclusive
/// bounds, every key required. A general schema compiler is a much larger thing
/// whose extra generality would be untested. What is general is the *seam*:
/// ``DecodingConstraint`` names what a constraint must do, this is one source of
/// one, and a compiled grammar is another conformance rather than a rewrite.
///
/// ### What the automaton accepts, precisely
/// ```
/// '{' ws ( '"' key '"' ws ':' ws integer ws ( ',' ws )? )+ '}'
/// ```
/// with the keys emitted **in the declared order**, exactly once each, and every
/// integer inside the bounds. Whitespace is permitted where JSON permits it, in
/// runs of at most ``whitespaceRun`` characters — bounded because an unbounded
/// run is a legal way for a constrained model to never finish.
///
/// ### Limits, stated
/// - **Order is fixed.** JSON objects are unordered and this constraint is not:
///   it requires the declared order. That is strictly more restrictive than the
///   schema and never produces an invalid document, but a model that would
///   rather emit the keys in another order is pushed rather than allowed.
/// - **Integers only, no leading zeros, no `+`.** `01` and `+1` are refused, as
///   JSON refuses them.
/// - **Bounds are checked digit by digit**, so a partially typed number that
///   cannot be completed inside the range is dead on the digit that made it so,
///   not at the end.
public struct JSONObjectSchema: Sendable, Hashable {
    /// The keys, in the order the object must declare them.
    public let integerProperties: [String]

    /// The inclusive range every value must fall inside.
    public let bounds: ClosedRange<Int>

    /// The longest run of whitespace permitted anywhere it is permitted at all.
    public let whitespaceRun: Int

    /// The keys' bytes, precomputed: the automaton matches one byte at a time
    /// and a `String` subscript is not that.
    let keyBytes: [[UInt8]]

    /// Digits in the longest number the bounds admit, which bounds how far a
    /// partially typed value may be extended.
    let maximumDigits: Int

    /// - Parameters:
    ///   - integerProperties: at least one key, none empty, none repeated.
    ///   - bounds: the inclusive range for every value.
    ///   - whitespaceRun: the longest permitted whitespace run. Zero forbids
    ///     whitespace entirely, which produces the most compact object and the
    ///     fewest reachable tokens.
    /// - Throws: ``EngineError/malformedField(_:)`` for an empty property list,
    ///   an empty or duplicated key, or a key holding a byte JSON would have to
    ///   escape — this constraint emits key bytes literally, so a key needing an
    ///   escape would be spelled wrongly rather than escaped.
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

    // MARK: - The automaton

    /// Where the object has got to.
    ///
    /// A value rather than a class so that "would this token be legal" is
    /// answered by running a *copy* forward and throwing it away, which is what
    /// makes the mask computable without any undo.
    public struct State: Sendable, Hashable {
        enum Phase: Sendable, Hashable {
            /// Before the opening brace.
            case start
            /// After `{` or `,`: expecting the next key's opening quote.
            case beforeKey(Int)
            /// Inside key `index`, `offset` bytes of it emitted.
            case inKey(index: Int, offset: Int)
            /// After the key's closing quote: expecting `:`.
            case beforeColon(Int)
            /// After `:`: expecting the first character of the value.
            case beforeValue(Int)
            /// Inside a value: `magnitude` so far over `digits` digits.
            case inValue(index: Int, magnitude: Int, digits: Int, negative: Bool)
            /// After a complete value: expecting `,` or `}`.
            case afterValue(Int)
            /// The object is closed. Nothing further is legal.
            case done
        }

        var phase: Phase = .start
        var whitespace = 0

        /// Whether the object has been closed, which is the only point at which
        /// a constrained generation has produced what it was asked for.
        public var isComplete: Bool {
            if case .done = phase { return true }
            return false
        }
    }

    /// The state a fresh object starts in.
    public var initialState: State { State() }

    /// Advances one byte, or reports the byte is not legal here.
    ///
    /// - Returns: the state after `byte`, or `nil` if the grammar forbids it.
    /// - Complexity: O(*maximumDigits*) in the worst case — the extendability
    ///   test for a digit — and O(1) otherwise.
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
            if let digit = Self.digit(byte) {
                // The first digit after a minus sign is a first digit, and is
                // held to the same leading-zero rule.
                guard digits > 0 else {
                    guard acceptsFirstDigit(digit, negative: negative) else { return nil }
                    next.phase = .inValue(
                        index: index, magnitude: digit, digits: 1, negative: negative)
                    return next
                }
                // JSON forbids a leading zero on anything but zero itself, so a
                // value that opened with `0` can only end.
                guard !(digits == 1 && magnitude == 0) else { return nil }
                let (scaled, overflowed) = magnitude.multipliedReportingOverflow(by: 10)
                guard !overflowed else { return nil }
                let extended = scaled + digit
                guard digits < maximumDigits,
                    isExtendable(magnitude: extended, digits: digits + 1, negative: negative)
                else { return nil }
                next.phase = .inValue(
                    index: index, magnitude: extended, digits: digits + 1, negative: negative)
            } else {
                guard digits > 0, let value = signed(magnitude, negative: negative),
                    bounds.contains(value)
                else { return nil }
                return step(State(phase: .afterValue(index), whitespace: 0), byte)
            }
        case .afterValue(let index):
            if byte == UInt8(ascii: ",") {
                guard index + 1 < keyBytes.count else { return nil }
                next.phase = .beforeKey(index + 1)
            } else if byte == UInt8(ascii: "}") {
                // Every property is required, so the object may only close once
                // the last one has a value.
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

    /// Runs a whole token's spelling through, all or nothing.
    ///
    /// - Returns: the state after every byte, or `nil` if any byte was illegal.
    ///   A token straddling a grammar decision — `":` as one token, `12,` as
    ///   another — is handled here and nowhere else, which is the reason the
    ///   automaton is per byte rather than per token.
    /// - Complexity: O(*bytes* · *maximumDigits*).
    public func consume(_ state: State, _ bytes: [UInt8]) -> State? {
        guard !bytes.isEmpty else { return nil }
        var current = state
        for byte in bytes {
            guard let advanced = step(current, byte) else { return nil }
            current = advanced
        }
        return current
    }

    // MARK: - Digits

    /// Whether some completion of this decimal prefix lands inside the bounds.
    ///
    /// A prefix of `c` digits extended by `k` more spans magnitudes
    /// `[m·10ᵏ, (m+1)·10ᵏ - 1]`, so the question is whether any `k` from zero up
    /// to the room remaining gives an interval that meets the bounds. Exact, and
    /// it is what lets a value be refused on the digit that made it impossible
    /// rather than after it is complete — by which point the model has committed
    /// and the only legal continuation would be none at all.
    ///
    /// - Complexity: O(*maximumDigits*).
    func isExtendable(magnitude: Int, digits: Int, negative: Bool) -> Bool {
        guard magnitude >= 0 else { return false }
        var scale = 1
        var remaining = Swift.max(maximumDigits - digits, 0)
        while true {
            let (low, lowOverflowed) = magnitude.multipliedReportingOverflow(by: scale)
            guard !lowOverflowed else { return false }
            let (high, highOverflowed) = low.addingReportingOverflow(scale - 1)
            guard !highOverflowed else { return false }
            let range = negative ? (-high)...(-low) : low...high
            if range.overlaps(bounds) { return true }
            guard remaining > 0, scale <= Int.max / 10 else { return false }
            remaining -= 1
            scale *= 10
        }
    }

    /// Whether a value may *open* with this digit.
    ///
    /// Not the same question as whether the digit is extendable, and the
    /// difference is a dead end rather than a rounding error. Under bounds of
    /// `1 ... 20`, the prefix `0` extends to `00 ... 09`, which overlaps —  so a
    /// pure extendability test admits it. But JSON forbids a leading zero on
    /// anything but zero itself, so `0` can only ever *be* zero, which is
    /// outside the bounds. Admitting it leaves the model having committed to a
    /// value it cannot finish and the constraint with nothing to allow, which
    /// surfaces as a generation that stops mid-object.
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
