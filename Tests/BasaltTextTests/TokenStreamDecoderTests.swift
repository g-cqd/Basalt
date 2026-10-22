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
        for identifier in 0 ..< tokenizer.vocabularySize {
            emitted.append(decoder.consume(identifier))
        }
        emitted.append(decoder.finish())

        #expect(emitted.joined() == "日本語")
        #expect(!emitted.joined().contains("\u{FFFD}"))
        // And the buffering is real rather than incidental: at least one token
        // completed nothing.
        #expect(emitted.contains(""))
    }

    @Test(arguments: 1 ... 5)
    func `every split of a multi-byte text reassembles it exactly`(size: Int) {
        let text = "aé日😀🇫🇷x👩‍👩‍👧‍👦z"
        let tokenizer = VocabularyStub(splitting: text, every: size)
        var decoder = tokenizer.streamDecoder()
        var output = ""
        for identifier in 0 ..< tokenizer.vocabularySize { output += decoder.consume(identifier) }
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

    // MARK: - The leading space

    @Test func `a continuation keeps the leading space a document start removes`() {
        // The whole bug, in four lines. Identical ids, and the only difference
        // is what the caller says about where the run begins. llama.cpp prints
        // generated tokens with `lstrip = 0` and keeps the space; a chat reply
        // is always a continuation, so keeping it is the case that ships.
        let tokenizer = VocabularyStub(
            pieces: [Array(" Hello".utf8), Array(" world".utf8)], prefixesSpace: true)

        var start = tokenizer.streamDecoder(from: .documentStart)
        #expect(start.consume(contentsOf: [0, 1]) + start.finish() == "Hello world")

        var resumed = tokenizer.streamDecoder(from: .continuation)
        #expect(resumed.consume(contentsOf: [0, 1]) + resumed.finish() == " Hello world")
    }

    @Test func `only the first piece can lose a space, and only one of them`() {
        // `lstrip` in llama.cpp is a bool widened to a count: at most one 0x20,
        // and only from the token the budget was spent on. A vocabulary whose
        // first piece is two spaces keeps the second.
        let tokenizer = VocabularyStub(
            pieces: [Array("  a".utf8), Array(" b".utf8)], prefixesSpace: true)
        #expect(tokenizer.decode([0, 1]) == " a b")
    }

    @Test func `a vocabulary that prefixes no space loses nothing at either position`() {
        // The other half. A byte-level alphabet spells its own spaces, so there
        // is no encoding artefact to take back and a decoder that took one
        // anyway would eat the model's first word.
        let tokenizer = VocabularyStub(pieces: [Array(" hi".utf8)], prefixesSpace: false)
        #expect(tokenizer.decode([0], from: .documentStart) == " hi")
        #expect(tokenizer.decode([0], from: .continuation) == " hi")
    }

    @Test func `a suppressed control token at the head spends the allowance`() {
        // llama.cpp's `detokenize` clears `remove_space` after the first
        // `token_to_piece` whatever it returned, and its `remove_special`
        // branch makes the same choice out loud: dropping a leading BOS sets
        // `remove_space = false` rather than moving the budget to the piece
        // behind it. The space after a special token is one the tokenizer would
        // also have inserted mid-document, so it belongs to the text.
        let tokenizer = VocabularyStub(
            pieces: [Array("<s>".utf8), Array(" Hello".utf8)], control: [0], prefixesSpace: true)
        #expect(tokenizer.decode([0, 1], skippingControlTokens: true) == " Hello")
        // And with the marker kept, the budget lands on `<s>`, which has no
        // space to give — so the same text comes out with the marker in front.
        #expect(tokenizer.decode([0, 1], skippingControlTokens: false) == "<s> Hello")
    }

    // MARK: - Agreement with the whole-sequence decoder

    @Test(arguments: [DecodingPosition.documentStart, .continuation], [true, false])
    func `the two decoders agree wherever the run begins`(
        position: DecodingPosition, skipping: Bool
    ) {
        // The requirement that makes this fix real: one of these paths is what
        // the app sees and the other is what the tests check, so a rule that
        // lived in two places would be a rule that held in one.
        let tokenizer = VocabularyStub(
            pieces: [
                Array("<s>".utf8), Array(" Mixed ".utf8), [0xE6, 0x97], [0xA5],
                Array(" tail".utf8)
            ],
            control: [0], prefixesSpace: true)
        let identifiers = Array(0 ..< tokenizer.vocabularySize)
        var decoder = tokenizer.streamDecoder(skippingControlTokens: skipping, from: position)
        let streamed = decoder.consume(contentsOf: identifiers) + decoder.finish()
        #expect(
            streamed
                == tokenizer.decode(
                    identifiers, skippingControlTokens: skipping, from: position))
    }

    @Test func `streaming and decoding the whole sequence agree`() {
        let text = "Mixed 日本語 and 😀 and plain ASCII, twice: 日本語 😀"
        for size in 1 ... 7 {
            let tokenizer = VocabularyStub(splitting: text, every: size)
            let identifiers = Array(0 ..< tokenizer.vocabularySize)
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
        (bytes: [0xC0, 0x80], complete: 2)
    ])
    func `the boundary scan holds exactly the unfinished tail`(
        bytes: [UInt8], complete: Int
    ) {
        #expect(TokenStreamDecoder.completePrefixLength(of: bytes) == complete)
    }
}
