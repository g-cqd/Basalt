public enum PieceEncoding: Sendable, Hashable {
    /// GPT-2's byte alphabet: each of the 256 byte values maps to a printable Unicode scalar — a space is `Ġ`, a newline `Ċ`, and byte 0x80 is `Ā`+128 — so every token is displayable text.
    case byteLevel

    /// SentencePiece: a space is `▁` (U+2581), and any byte the vocabulary cannot spell is a whole token written `<0xNN>`.
    case sentencePiece

    /// Throws `malformedVocabulary` for a token holding a scalar outside `byteLevel`'s alphabet — refused rather than passed through as raw UTF-8, which is exactly how a mis-declared vocabulary would reach production reading almost right.
    func appendBytes(of token: String, to bytes: inout [UInt8]) throws(TokenizerError) {
        switch self {
            case .byteLevel:
                for scalar in token.unicodeScalars {
                    guard let byte = Self.byteLevelAlphabet.byte(for: scalar) else {
                        throw TokenizerError.malformedVocabulary(
                            "token \(token.debugDescription) holds \(scalar.debugDescription), "
                                + "which is not in the byte-level alphabet")
                    }
                    bytes.append(byte)
                }
            case .sentencePiece:
                if let byte = Self.byteFallbackValue(of: token) {
                    bytes.append(byte)
                    return
                }
                for scalar in token.unicodeScalars {
                    if scalar == Self.metaspace {
                        bytes.append(0x20)
                    } else {
                        UTF8.encode(scalar) { bytes.append($0) }
                    }
                }
        }
    }

    /// The space stand-in SentencePiece writes, U+2581 LOWER ONE EIGHTH BLOCK.
    static let metaspace: Unicode.Scalar = "\u{2581}"

    /// The byte a `<0xNN>` token stands for, matched on the exact six-character shape (not a prefix) so a genuine token reading `<0x` followed by text isn't mistaken for one, or `nil` otherwise.
    static func byteFallbackValue(of token: String) -> UInt8? {
        let scalars = Array(token.unicodeScalars)
        guard scalars.count == 6,
            scalars[0] == "<", scalars[1] == "0", scalars[2] == "x", scalars[5] == ">",
            let high = scalars[3].hexadecimalValue, let low = scalars[4].hexadecimalValue
        else { return nil }
        return high << 4 | low
    }

    /// GPT-2's byte alphabet as a table both ways: the reverse direction is an array indexed by scalar (not a dictionary) since every alphabet scalar is below U+0200, so a 512-entry table beats a hash+probe per byte.
    struct ByteLevelAlphabet: Sendable {
        let scalars: [Unicode.Scalar]

        private let bytes: [UInt16]

        private static let scalarBound = 0x200

        init() {
            // Scalars that stand for themselves: printable ASCII except space, plus Latin-1's printable range; everything else is assigned U+0100 upward in byte order — GPT-2's `bytes_to_unicode`.
            var direct: Set<UInt8> = []
            for range in [UInt8(0x21) ... 0x7E, UInt8(0xA1) ... 0xAC, UInt8(0xAE) ... 0xFF] {
                direct.formUnion(range)
            }
            var scalars: [Unicode.Scalar] = []
            scalars.reserveCapacity(256)
            var bytes = [UInt16](repeating: .max, count: Self.scalarBound)
            var next = UInt32(0x100)
            for byte in UInt8.min ... UInt8.max {
                let value = direct.contains(byte) ? UInt32(byte) : next
                if !direct.contains(byte) { next += 1 }
                // Every value here is a Unicode scalar by construction — either a byte below 0x100 or a counter that stops at 0x143 — so the `?? "\u{FFFD}"` fallback never actually fires.
                let scalar = Unicode.Scalar(value) ?? "\u{FFFD}"
                scalars.append(scalar)
                bytes[Int(value)] = UInt16(byte)
            }
            self.scalars = scalars
            self.bytes = bytes
        }

        func byte(for scalar: Unicode.Scalar) -> UInt8? {
            let value = Int(scalar.value)
            guard value < Self.scalarBound else { return nil }
            let byte = bytes[value]
            return byte == .max ? nil : UInt8(truncatingIfNeeded: byte)
        }
    }

    static let byteLevelAlphabet = ByteLevelAlphabet()
}

extension Unicode.Scalar {
    fileprivate var hexadecimalValue: UInt8? {
        switch self {
            case "0" ... "9": UInt8(value - 0x30)
            case "a" ... "f": UInt8(value - 0x61 + 10)
            case "A" ... "F": UInt8(value - 0x41 + 10)
            default: nil
        }
    }
}
