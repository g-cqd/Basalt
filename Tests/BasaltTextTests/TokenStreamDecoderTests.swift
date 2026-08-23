import Testing

@testable import BasaltText

@Suite("Streaming detokenisation")
struct TokenStreamDecoderTests {
    // MARK: - The reason this type exists

    @Test func `a character split across two tokens is never emitted in halves`() {
        // "日" is E6 97 A5. Split every two bytes and its third byte arrives
        // with the first byte of "本", so a decoder that converts each token on
        // its own emits U+FFFD twice before the character exists.
        let tokenizer = VocabularyStub(splitting: "日本語", every: 2)
        var decoder = tokenizer.streamDecoder()

        var emitted: [String] = []
        for identifier in 0..<tokenizer.vocabularySize {
            emitted.append(decoder.consume(identifier))
        }
        emitted.append(decoder.finish())

        #expect(emitted.joined() == "日本語")
        #expect(!emitted.joined().contains("\u{FFFD}"))
        // And the buffering is real rather than incidental: at least one token
        // completed nothing.
        #expect(emitted.contains(""))
    }

    @Test(arguments: 1...5)
    func `every split of a multi-byte text reassembles it exactly`(size: Int) {
        let text = "aé日😀🇫🇷x👩‍👩‍👧‍👦z"
        let tokenizer = VocabularyStub(splitting: text, every: size)
        var decoder = tokenizer.streamDecoder()
        var output = ""
        for identifier in 0..<tokenizer.vocabularySize { output += decoder.consume(identifier) }
        output += decoder.finish()
        #expect(output == text)
    }

    @Test func `a four-byte scalar arriving one byte at a time emits once, at the end`() {
        // U+1F600 is F0 9F 98 80.
        let tokenizer = VocabularyStub(pieces: [[0xF0], [0x9F], [0x98], [0x80]])
        var decoder = tokenizer.streamDecoder()
        #expect(decoder.consume(0) == "")
        #expect(decoder.consume(1) == "")
        #expect(decoder.consume(2) == "")
        #expect(decoder.consume(3) == "😀")
        #expect(!decoder.isBuffering)
    }

    @Test func `text before an unfinished character is emitted without waiting for it`() {
        let tokenizer = VocabularyStub(pieces: [Array("done ".utf8) + [0xE6, 0x97], [0xA5]])
        var decoder = tokenizer.streamDecoder()
        #expect(decoder.consume(0) == "done ")
        #expect(decoder.isBuffering)
        #expect(decoder.consume(1) == "日")
    }

    // MARK: - Ending badly

    @Test func `a stream that stops mid-character returns what it held, marked`() {
        let tokenizer = VocabularyStub(pieces: [[0xE6, 0x97]])
        var decoder = tokenizer.streamDecoder()
        #expect(decoder.consume(0) == "")
        let tail = decoder.finish()
        #expect(tail == "\u{FFFD}")
        #expect(!decoder.isBuffering)
    }

    @Test func `finishing an empty stream returns nothing`() {
        let tokenizer = VocabularyStub(pieces: [])
        var decoder = tokenizer.streamDecoder()
        #expect(decoder.finish() == "")
    }

    @Test func `a byte that cannot start a character is not held forever`() {
        // 0xFF is not a leading byte under any encoding. Holding it would stall
        // the stream waiting for a continuation nothing will send.
        let tokenizer = VocabularyStub(pieces: [[0xFF], Array("ok".utf8)])
        var decoder = tokenizer.streamDecoder()
        #expect(decoder.consume(0) == "\u{FFFD}")
        #expect(decoder.consume(1) == "ok")
    }

    @Test func `a lone continuation byte does not stall the stream`() {
        let tokenizer = VocabularyStub(pieces: [[0x80, 0x80, 0x80, 0x80, 0x80], Array("ok".utf8)])
        var decoder = tokenizer.streamDecoder()
        _ = decoder.consume(0)
        #expect(decoder.consume(1) == "ok")
    }

    // MARK: - Control tokens

    @Test func `control tokens are dropped by default and kept on request`() {
        let tokenizer = VocabularyStub(
            pieces: [Array("hi".utf8), Array("<|im_end|>".utf8)], control: [1])

        var skipping = tokenizer.streamDecoder()
        #expect(skipping.consume(0) + skipping.consume(1) == "hi")

        var keeping = tokenizer.streamDecoder(skippingControlTokens: false)
        #expect(keeping.consume(0) + keeping.consume(1) == "hi<|im_end|>")
    }

    // MARK: - Agreement with the whole-sequence decoder

    @Test func `streaming and decoding the whole sequence agree`() {
        let text = "Mixed 日本語 and 😀 and plain ASCII, twice: 日本語 😀"
        for size in 1...7 {
            let tokenizer = VocabularyStub(splitting: text, every: size)
            let identifiers = Array(0..<tokenizer.vocabularySize)
            var decoder = tokenizer.streamDecoder()
            let streamed = decoder.consume(contentsOf: identifiers) + decoder.finish()
            #expect(streamed == tokenizer.decode(identifiers))
        }
    }

    // MARK: - The boundary rule itself

    @Test func `an id outside the vocabulary contributes nothing rather than a replacement`() {
        let tokenizer = VocabularyStub(pieces: [Array("a".utf8)])
        var decoder = tokenizer.streamDecoder()
        #expect(decoder.consume(9_999) == "")
        #expect(decoder.consume(-1) == "")
        #expect(decoder.consume(0) == "a")
    }

    @Test(arguments: [
        (bytes: [UInt8](), complete: 0),
        (bytes: [0x61], complete: 1),
        (bytes: [0xC3], complete: 0),
        (bytes: [0xC3, 0xA9], complete: 2),
        (bytes: [0x61, 0xE6, 0x97], complete: 1),
        (bytes: [0x61, 0xE6, 0x97, 0xA5], complete: 4),
        (bytes: [0xF0, 0x9F, 0x98], complete: 0),
        (bytes: [0xC0, 0x80], complete: 2),
    ])
    func `the boundary scan holds exactly the unfinished tail`(
        bytes: [UInt8], complete: Int
    ) {
        #expect(TokenStreamDecoder.completePrefixLength(of: bytes) == complete)
    }
}
