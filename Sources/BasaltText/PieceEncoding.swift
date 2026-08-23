/// How a vocabulary spells the bytes a token stands for.
///
/// Both schemes exist because a vocabulary entry is a `String` and the thing it
/// represents is a byte sequence, which is not always valid text. They solve it
/// in opposite directions and neither is inferrable from the tokens alone: a
/// short vocabulary of ASCII words is a legal reading under either, and reading
/// it under the wrong one silently corrupts every non-ASCII character.
public enum PieceEncoding: Sendable, Hashable {
    /// GPT-2's byte alphabet: each of the 256 byte values is mapped to a
    /// printable Unicode scalar, so every token is displayable text. A space is
    /// `Ġ`, a newline `Ċ`, and byte `0x80` is `Ā`+128.
    case byteLevel

    /// SentencePiece: a space is `▁` (U+2581) and any byte the vocabulary
    /// cannot spell is a whole token written `<0xNN>`.
    case sentencePiece

    /// Appends the bytes `token` stands for.
    ///
    /// - Throws: ``TokenizerError/malformedVocabulary(_:)`` when a token holds a
    ///   scalar outside ``byteLevel``'s alphabet, which means the vocabulary is
    ///   not the encoding it was declared to be. Refused rather than passed
    ///   through as its own UTF-8, because passing it through is exactly how a
    ///   mis-declared vocabulary reaches production reading almost right.
    /// - Complexity: O(*n*) in the token's scalars.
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

    /// The byte a `<0xNN>` token stands for, or `nil` for anything else.
    ///
    /// Matched on the exact six-character shape rather than by parsing a
    /// prefix, so a genuine token reading `<0x` followed by text is not
    /// mistaken for one.
    ///
    /// - Complexity: O(1).
    static func byteFallbackValue(of token: String) -> UInt8? {
        let scalars = Array(token.unicodeScalars)
        guard scalars.count == 6,
            scalars[0] == "<", scalars[1] == "0", scalars[2] == "x", scalars[5] == ">",
            let high = scalars[3].hexadecimalValue, let low = scalars[4].hexadecimalValue
        else { return nil }
        return high << 4 | low
    }

    /// GPT-2's byte alphabet, as a table both ways.
    ///
    /// Built once and shared. The reverse direction is an array indexed by
    /// scalar value rather than a dictionary: every scalar in the alphabet is
    /// below U+0200, so a 512-entry table answers in one load where a hash
    /// would cost a hash and a probe per byte of every token decoded.
    struct ByteLevelAlphabet: Sendable {
        /// Byte value → the scalar that spells it.
        let scalars: [Unicode.Scalar]

        /// Scalar value → byte, or 0xFFFF for a scalar outside the alphabet.
        private let bytes: [UInt16]

        /// One past the largest scalar in the alphabet.
        private static let scalarBound = 0x200

        init() {
            // The scalars that stand for themselves: printable ASCII except
            // space, plus Latin-1's printable range. Everything else is
            // assigned U+0100 upwards in byte order.
            var direct: Set<UInt8> = []
            for range in [UInt8(0x21)...0x7E, UInt8(0xA1)...0xAC, UInt8(0xAE)...0xFF] {
                direct.formUnion(range)
            }
            var scalars: [Unicode.Scalar] = []
            scalars.reserveCapacity(256)
            var bytes = [UInt16](repeating: .max, count: Self.scalarBound)
            var next = UInt32(0x100)
            for byte in UInt8.min...UInt8.max {
                let value = direct.contains(byte) ? UInt32(byte) : next
                if !direct.contains(byte) { next += 1 }
                // Every value here is a Unicode scalar by construction: it is
                // either a byte below 0x100 or a counter that stops at 0x143.
                let scalar = Unicode.Scalar(value) ?? "\u{FFFD}"
                scalars.append(scalar)
                bytes[Int(value)] = UInt16(byte)
            }
            self.scalars = scalars
            self.bytes = bytes
        }

        /// - Complexity: O(1).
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
    /// The scalar's value as a hexadecimal digit, or `nil` if it is not one.
    fileprivate var hexadecimalValue: UInt8? {
        switch self {
        case "0"..."9": UInt8(value - 0x30)
        case "a"..."f": UInt8(value - 0x61 + 10)
        case "A"..."F": UInt8(value - 0x41 + 10)
        default: nil
        }
    }
}
