/// Turns tokens into text one at a time, without ever emitting half a
/// character.
///
/// The problem this exists for is not obvious until it is in front of a user. A
/// vocabulary is a table of *byte* sequences, and nothing makes a token's bytes
/// end on a character boundary: "日本語" is nine UTF-8 bytes across three or
/// four tokens on most vocabularies, and an emoji with a skin-tone modifier is
/// routinely five. A decoder that converts each token to a `String` as it
/// arrives has to decide what to do with a two-byte prefix of a three-byte
/// scalar, and every such decoder decides U+FFFD — so the user watches a stream
/// of replacement characters resolve into text, or worse, does not, because the
/// substitution is permanent and the next token's bytes no longer complete
/// anything.
///
/// So this buffers bytes rather than text, and emits only the prefix that is
/// whole. The held-back remainder is never more than three bytes.
///
/// Not `Sendable`-across-a-boundary by accident: it is a `struct` with `mutating`
/// methods, so a decode loop owns one and there is nothing to share.
public struct TokenStreamDecoder: Sendable {
    private let tokenizer: any TextTokenizer
    private let skipsControlTokens: Bool

    /// Bytes emitted by tokens seen so far and not yet handed out, which is
    /// always a prefix of one incomplete scalar.
    private var pending: [UInt8]

    /// llama.cpp's `remove_space`, unspent until the first token arrives.
    private var prefixSpace: PrefixSpaceBudget

    /// - Parameters:
    ///   - skippingControlTokens: Whether markup such as `<|im_end|>` is
    ///     dropped rather than emitted as text.
    ///   - position: Where in a document these tokens begin. `.documentStart` —
    ///     the default — takes the leading space a SentencePiece vocabulary put
    ///     in front, exactly as `llama_detokenize` does, and agrees token for
    ///     token with ``TextTokenizer/decode(_:skippingControlTokens:from:)``
    ///     given the same argument. Pass ``DecodingPosition/continuation`` for
    ///     tokens the model generated after a prompt, which is what llama.cpp's
    ///     own streaming path does and what a chat reply always is.
    public init(
        tokenizer: any TextTokenizer,
        skippingControlTokens: Bool = true,
        from position: DecodingPosition = .documentStart
    ) {
        self.tokenizer = tokenizer
        self.skipsControlTokens = skippingControlTokens
        prefixSpace = PrefixSpaceBudget(
            position, vocabularyPrefixesSpace: tokenizer.prefixesSpace)
        pending = []
        pending.reserveCapacity(8)
    }

    /// Accepts one token and returns whatever text is now complete.
    ///
    /// Returns the empty string when the token only extended a character that
    /// is still unfinished, which is normal and not an error. Every byte handed
    /// in comes back out exactly once, in order, across the whole stream —
    /// bar the one leading space ``DecodingPosition/documentStart`` removes.
    ///
    /// - Complexity: O(*n*) in the token's bytes.
    public mutating func consume(_ identifier: Int) -> String {
        let dropped = skipsControlTokens && tokenizer.specialTokens.control.contains(identifier)
        if !dropped { tokenizer.appendBytes(of: identifier, to: &pending) }
        // Spent here rather than after the guard, so that a suppressed control
        // token at the head of the run consumes the allowance instead of moving
        // it onto the piece behind it. That is llama.cpp's ordering; see
        // ``DecodingPosition/documentStart``.
        prefixSpace.spend(on: &pending)
        guard !dropped else { return "" }
        let boundary = Self.completePrefixLength(of: pending)
        guard boundary > 0 else { return "" }
        let text = String(decoding: pending[..<boundary], as: UTF8.self)
        pending.removeFirst(boundary)
        return text
    }

    /// Accepts a run of tokens and returns whatever text is now complete.
    ///
    /// - Complexity: O(*n*) in the run's bytes.
    public mutating func consume(contentsOf identifiers: some Sequence<Int>) -> String {
        var text = ""
        for identifier in identifiers { text += consume(identifier) }
        return text
    }

    /// Ends the stream and returns anything still held.
    ///
    /// A stream that stops in the middle of a character has been truncated —
    /// the context ran out, the user cancelled — and the held bytes are real
    /// output that would otherwise be dropped silently. They come back with
    /// U+FFFD standing in for the unfinished character, which is what a
    /// truncation looks like everywhere else.
    ///
    /// - Complexity: O(1).
    public mutating func finish() -> String {
        guard !pending.isEmpty else { return "" }
        let text = String(decoding: pending, as: UTF8.self)
        pending.removeAll(keepingCapacity: true)
        return text
    }

    /// Whether the decoder is holding a partial character.
    public var isBuffering: Bool { !pending.isEmpty }

    /// How much of `bytes` ends on a character boundary.
    ///
    /// Only the last three bytes can belong to an unfinished scalar, so the
    /// scan is bounded whatever the buffer's length. A byte sequence that is
    /// not merely unfinished but *invalid* — a continuation byte with no
    /// leader, a length no encoding uses — is reported as complete rather than
    /// held: holding it would stall the stream forever waiting for a
    /// continuation that a correct vocabulary will never send, and letting it
    /// through surfaces the corruption as one U+FFFD at the place it happened.
    ///
    /// - Complexity: O(1).
    static func completePrefixLength(of bytes: [UInt8]) -> Int {
        let end = bytes.count
        let limit = Swift.max(0, end - 4)
        var index = end - 1
        while index >= limit {
            let byte = bytes[index]
            // Continuation bytes cannot start a scalar; keep walking back.
            if byte & 0b1100_0000 == 0b1000_0000 {
                index -= 1
                continue
            }
            guard let length = Self.scalarLength(leadingBy: byte) else { return end }
            return index + length <= end ? end : index
        }
        return end
    }

    /// How many bytes the scalar starting with `byte` occupies, or `nil` when
    /// `byte` cannot start one.
    ///
    /// The ranges exclude the overlong and out-of-range leaders UTF-8 forbids
    /// (0xC0, 0xC1, and 0xF5 upwards), so a corrupt buffer is recognised as
    /// corrupt here rather than held pending bytes that would complete a
    /// sequence no encoder produces.
    ///
    /// - Complexity: O(1).
    private static func scalarLength(leadingBy byte: UInt8) -> Int? {
        switch byte {
        case 0x00...0x7F: 1
        case 0xC2...0xDF: 2
        case 0xE0...0xEF: 3
        case 0xF0...0xF4: 4
        default: nil
        }
    }
}
