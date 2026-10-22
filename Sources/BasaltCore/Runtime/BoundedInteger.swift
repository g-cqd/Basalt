/// The digits of a JSON integer that must land in a range, one byte at a time.
///
/// A digit is admitted only if some continuation of the digits so far can still end inside `bounds`, so a
/// constrained sampler is never led into a prefix it cannot finish: after `1` with bounds `1...20` a `3` is
/// refused (13 is fine, but `3` at the second place of `...2x` is not) only when no completion remains.
public struct BoundedInteger: Sendable, Hashable {
    public let bounds: ClosedRange<Int>

    let maximumDigits: Int

    public init(bounds: ClosedRange<Int>) {
        self.bounds = bounds
        self.maximumDigits = String(Swift.max(bounds.lowerBound.magnitude, bounds.upperBound.magnitude)).count
    }

    /// The digits read so far: their value without sign, how many, and whether a minus opened them.
    public struct Progress: Sendable, Hashable {
        public var magnitude: Int
        public var digits: Int
        public var negative: Bool

        public init(magnitude: Int, digits: Int, negative: Bool) {
            self.magnitude = magnitude
            self.digits = digits
            self.negative = negative
        }
    }

    /// The first byte of a value: a minus (only if a negative number is in range) or a first digit.
    public func start(_ byte: UInt8) -> Progress? {
        if byte == UInt8(ascii: "-") {
            guard bounds.lowerBound < 0 else { return nil }
            return Progress(magnitude: 0, digits: 0, negative: true)
        }
        guard let digit = Self.digit(byte), acceptsFirstDigit(digit, negative: false) else { return nil }
        return Progress(magnitude: digit, digits: 1, negative: false)
    }

    /// A digit appended to `progress`, or `nil` if no completion would stay in range.
    public func extend(_ progress: Progress, withDigit digit: Int) -> Progress? {
        // The digit right after a minus sign is still a "first digit" and gets the same leading-zero rule.
        guard progress.digits > 0 else {
            guard acceptsFirstDigit(digit, negative: progress.negative) else { return nil }
            return Progress(magnitude: digit, digits: 1, negative: progress.negative)
        }
        // JSON forbids a leading zero on anything but zero itself, so a value that opened with 0 can only end here.
        guard !(progress.digits == 1 && progress.magnitude == 0) else { return nil }
        let (scaled, overflowed) = progress.magnitude.multipliedReportingOverflow(by: 10)
        guard !overflowed else { return nil }
        let extended = scaled + digit
        guard progress.digits < maximumDigits,
            isExtendable(magnitude: extended, digits: progress.digits + 1, negative: progress.negative)
        else { return nil }
        return Progress(magnitude: extended, digits: progress.digits + 1, negative: progress.negative)
    }

    /// Whether the digits so far are a whole value inside the range.
    public func isComplete(_ progress: Progress) -> Bool {
        guard progress.digits > 0 else { return false }
        return bounds.contains(progress.negative ? -progress.magnitude : progress.magnitude)
    }

    /// A c-digit prefix extended by k more spans [m·10^k, (m+1)·10^k - 1]; true if any k up to the room left overlaps bounds.
    private func isExtendable(magnitude: Int, digits: Int, negative: Bool) -> Bool {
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

    public static func digit(_ byte: UInt8) -> Int? {
        byte >= UInt8(ascii: "0") && byte <= UInt8(ascii: "9") ? Int(byte - UInt8(ascii: "0")) : nil
    }
}
