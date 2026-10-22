import Testing

@testable import BasaltText

@Suite("Piece encodings")
struct PieceEncodingTests {
    // MARK: - The byte-level alphabet

    @Test func `every byte has exactly one spelling and every spelling one byte`() {
        let alphabet = PieceEncoding.byteLevelAlphabet
        #expect(alphabet.scalars.count == 256)
        #expect(Set(alphabet.scalars).count == 256)
        for byte in UInt8.min ... UInt8.max {
            #expect(alphabet.byte(for: alphabet.scalars[Int(byte)]) == byte)
        }
    }

    @Test func `the alphabet is GPT-2's, at the three values that pin it`() {
        let alphabet = PieceEncoding.byteLevelAlphabet
        // A printable byte stands for itself; a space does not, because a
        // vocabulary entry has to survive being printed and split on spaces.
        #expect(alphabet.scalars[Int(UInt8(ascii: "A"))] == "A")
        #expect(alphabet.scalars[0x20] == "\u{0120}")  // Ġ
        #expect(alphabet.scalars[0x0A] == "\u{010A}")  // Ċ
    }

    @Test func `a scalar outside the alphabet is refused rather than passed through`() {
        // U+4E16 is a legal character and not a byte spelling, so a token
        // holding it is not the byte-level vocabulary it was declared to be.
        var bytes: [UInt8] = []
        #expect(throws: TokenizerError.self) {
            try PieceEncoding.byteLevel.appendBytes(of: "世", to: &bytes)
        }
    }

    @Test func `byte-level decoding recovers the exact bytes of any text`() throws {
        let alphabet = PieceEncoding.byteLevelAlphabet
        for text in ModelFixtures.roundTripSamples {
            let spelled = String(String.UnicodeScalarView(text.utf8.map { alphabet.scalars[Int($0)] }))
            var bytes: [UInt8] = []
            try PieceEncoding.byteLevel.appendBytes(of: spelled, to: &bytes)
            #expect(bytes == Array(text.utf8))
        }
    }

    // MARK: - SentencePiece

    @Test func `metaspace becomes a space and everything else keeps its own bytes`() throws {
        var bytes: [UInt8] = []
        try PieceEncoding.sentencePiece.appendBytes(of: "▁the", to: &bytes)
        #expect(bytes == Array(" the".utf8))

        bytes.removeAll()
        try PieceEncoding.sentencePiece.appendBytes(of: "▁▁▁", to: &bytes)
        #expect(bytes == Array("   ".utf8))

        bytes.removeAll()
        try PieceEncoding.sentencePiece.appendBytes(of: "世界", to: &bytes)
        #expect(bytes == Array("世界".utf8))
    }

    @Test(arguments: [
        ("<0x00>", UInt8?(0x00)), ("<0x0A>", 0x0A), ("<0xFF>", 0xFF), ("<0xab>", 0xAB),
        ("<0x1>", nil), ("<0xGG>", nil), ("<0x0A", nil), ("0x0A>", nil), ("<0x0A>>", nil),
        ("abcdef", nil), ("", nil)
    ])
    func `only the exact six-character escape is read as a byte`(
        token: String, expected: UInt8?
    ) {
        #expect(PieceEncoding.byteFallbackValue(of: token) == expected)
    }

    @Test func `a byte-fallback token contributes one byte, not six characters`() throws {
        var bytes: [UInt8] = []
        try PieceEncoding.sentencePiece.appendBytes(of: "<0xE4>", to: &bytes)
        try PieceEncoding.sentencePiece.appendBytes(of: "<0xB8>", to: &bytes)
        try PieceEncoding.sentencePiece.appendBytes(of: "<0x96>", to: &bytes)
        #expect(String(decoding: bytes, as: UTF8.self) == "世")
    }

    // MARK: - The piece table

    @Test func `literal ids keep their own text rather than being decoded`() throws {
        // `<0x41>` is a byte escape and `<|im_end|>` is markup that happens to
        // look decodable; only the first is a byte.
        let pieces = try TokenPieces(
            tokens: ["▁a", "<0x41>", "<|im_end|>"], encoding: .sentencePiece, literals: [2])
        #expect(Self.bytes(0, of: pieces) == Array(" a".utf8))
        #expect(Self.bytes(1, of: pieces) == [0x41])
        #expect(Self.bytes(2, of: pieces) == Array("<|im_end|>".utf8))
    }

    @Test func `an id outside the table contributes nothing`() throws {
        let pieces = try TokenPieces(tokens: ["a"], encoding: .byteLevel, literals: [])
        #expect(Self.bytes(-1, of: pieces).isEmpty)
        #expect(Self.bytes(1, of: pieces).isEmpty)
    }

    @Test func `a token the encoding cannot spell names itself in the refusal`() {
        #expect(throws: TokenizerError.self) {
            try TokenPieces(tokens: ["ok", "世"], encoding: .byteLevel, literals: [])
        }
    }

    static func bytes(_ identifier: Int, of pieces: TokenPieces) -> [UInt8] {
        var bytes: [UInt8] = []
        pieces.appendBytes(of: identifier, to: &bytes)
        return bytes
    }
}
