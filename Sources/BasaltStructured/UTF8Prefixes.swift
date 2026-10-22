import AemiKernel

/// What may follow a UTF-8 lead byte, read from AemiKernel's validator.
///
/// AemiKernel decides what a well-formed sequence is, but only for a whole one: it cannot say whether `ED A0`
/// is a legal start. A byte-at-a-time grammar has to say so as the byte arrives, or it walks into a prefix it
/// cannot finish. Rather than restate RFC 3629's table here, this asks the validator: for each lead byte, which
/// second bytes make a sequence it accepts. The bytes after the second are `80...BF` in every form, which the
/// tests check against the validator exhaustively for two bytes and by sampling past that.
enum UTF8Prefixes {
    struct Continuation: Sendable {
        /// Bytes still owed after the lead.
        let remaining: Int
        /// The range the very next byte must fall in.
        let low: UInt8
        let high: UInt8
    }

    /// Indexed by lead byte; `nil` for a byte that cannot lead a multi-byte sequence.
    static let leads: [Continuation?] = (0 ... 255)
        .map { lead in
            guard lead >= 0x80, let length = UTF8Validation.leadLength(UInt8(lead)) else { return nil }
            let second = (UInt8(0x80) ... UInt8(0xBF)).filter { accepts(lead: UInt8(lead), second: $0, length: length) }
            guard let low = second.first, let high = second.last else { return nil }
            return Continuation(remaining: length - 1, low: low, high: high)
        }

    private static func accepts(lead: UInt8, second: UInt8, length: Int) -> Bool {
        let window = [lead, second] + [UInt8](repeating: 0x80, count: length - 2)
        return window.withUnsafeBufferPointer { buffer in
            guard let base = buffer.baseAddress else { return false }
            return unsafe UTF8Validation.sequenceLength(base, 0, length) == length
        }
    }
}
