/// What the engine needs from a vocabulary.
///
/// Basalt's own protocol rather than the third-party tokenizer's type, so that
/// the boundary is one file wide. A caller writes against these six members;
/// the implementation behind them is `huggingface/swift-transformers` today and
/// the decision to keep it is reviewable rather than load-bearing.
///
/// The surface is deliberately smaller than a tokenizer library's. There is no
/// batching, no offsets, no attention masks and no truncation, because a local
/// decoder-only runtime needs none of them, and every one of them would be a
/// method whose semantics this package would have to define and test.
///
/// ``appendBytes(of:to:)`` is here and `decode` is not, which looks backwards
/// and is the point: bytes are the primitive a vocabulary actually stores, text
/// is derived from them, and deriving it here rather than per-implementation is
/// what makes streaming decode correct and round-trips exact. See
/// ``TokenStreamDecoder``.
public protocol TextTokenizer: Sendable {
    /// Tokens in the vocabulary, which is the width of the model's output
    /// layer and therefore the length of a logits vector.
    var vocabularySize: Int { get }

    /// The ids that are not text.
    var specialTokens: SpecialTokens { get }

    /// The model's own conversation format, when it ships one.
    var chatTemplate: ChatTemplate? { get }

    /// Whether encoding puts a space in front of the text.
    ///
    /// SentencePiece's `add_dummy_prefix`, which is on for Llama and Mistral
    /// and off for Gemma. It exists so that a word is spelled the same at the
    /// start of a sentence as in the middle, and it means the bytes a sequence
    /// decodes to have one more space at the front than the text that produced
    /// them. Decoding takes it back off *at the start of a document and nowhere
    /// else*; see ``DecodingPosition`` and
    /// ``decode(_:skippingControlTokens:from:)``.
    ///
    /// llama.cpp's `add_space_prefix`, and it gates the removal there for the
    /// same reason: a vocabulary that never adds a space has none to take back.
    var prefixesSpace: Bool { get }

    /// Turns text into ids.
    ///
    /// - Parameter addingSpecialTokens: Whether the model's own convention for
    ///   framing a sequence applies — a leading BOS, a trailing EOS. Pass
    ///   `false` for text that is already framed, which is what a rendered chat
    ///   template is: the template emits its own markers, and adding another
    ///   BOS in front of them is the single most common way to make a
    ///   fine-tuned model answer badly.
    /// - Complexity: O(*n* log *n*) in the text's bytes, from the merge queue.
    func encode(_ text: String, addingSpecialTokens: Bool) -> [Int]

    /// Appends the bytes token `identifier` stands for.
    ///
    /// Appends nothing for an id outside the vocabulary.
    ///
    /// - Complexity: O(*n*) in the token's bytes.
    func appendBytes(of identifier: Int, to bytes: inout [UInt8])

    /// The vocabulary's spelling of `identifier` — `Ġhello`, `▁the`, `<0x0A>`.
    ///
    /// The stored form rather than the text it stands for, because that is what
    /// a vocabulary dump, a bug report and a merge table all show.
    func token(for identifier: Int) -> String?

    /// The id of a vocabulary entry spelled exactly `token`, or `nil`.
    func identifier(for token: String) -> Int?
}

extension TextTokenizer {
    /// Byte-level vocabularies spell a space, so they never add one.
    public var prefixesSpace: Bool { false }

    /// Turns text into ids, framed the way the model expects.
    ///
    /// - Complexity: O(*n* log *n*) in the text's bytes.
    public func encode(_ text: String) -> [Int] {
        encode(text, addingSpecialTokens: true)
    }

    /// Turns ids back into text.
    ///
    /// Exact: the bytes of every token are concatenated and read as UTF-8 once,
    /// so `decode(encode(text))` returns `text` unchanged for any input the
    /// vocabulary can spell. Nothing here tidies the result — no space is
    /// removed before a full stop, no contraction is rejoined — because a
    /// decoder that improves its input cannot round-trip and a caller cannot
    /// tell which of its characters survived.
    ///
    /// The single exception is ``prefixesSpace``, and only at
    /// ``DecodingPosition/documentStart``: the space the *encoder* put in front
    /// comes back off. That is not tidying — the space is not in the caller's
    /// text, so leaving it in is what would break the round trip — and it is
    /// spent on the first token of the run and no other, which is llama.cpp's
    /// `remove_space` exactly. `transformers` removes it the same way, with a
    /// `Strip` stage at the end of the decoder.
    ///
    /// - Parameters:
    ///   - skippingControlTokens: Whether markup ids are dropped.
    ///   - position: Where in a document `identifiers` begins.
    ///     ``DecodingPosition/continuation`` for anything the model generated
    ///     after a prompt. Whatever is passed here, this and
    ///     ``streamDecoder(skippingControlTokens:from:)`` produce the same text
    ///     for the same ids.
    /// - Complexity: O(*n*) in the tokens' bytes.
    public func decode(
        _ identifiers: some Sequence<Int>, skippingControlTokens: Bool = false,
        from position: DecodingPosition = .documentStart
    ) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(identifiers.underestimatedCount * 8)
        let control = specialTokens.control
        var prefixSpace = PrefixSpaceBudget(position, vocabularyPrefixesSpace: prefixesSpace)
        for identifier in identifiers {
            let dropped = skippingControlTokens && control.contains(identifier)
            if !dropped { appendBytes(of: identifier, to: &bytes) }
            // Before any later token can contribute, so the allowance can only
            // ever reach the run's first piece — and is spent even when that
            // piece was suppressed. See ``DecodingPosition/documentStart``.
            prefixSpace.spend(on: &bytes)
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    /// A decoder that emits text as tokens arrive, never mid-character.
    ///
    /// - Parameter position: Where in a document the stream begins;
    ///   ``DecodingPosition/continuation`` for a reply that follows a prompt.
    /// - Complexity: O(1).
    public func streamDecoder(
        skippingControlTokens: Bool = true, from position: DecodingPosition = .documentStart
    ) -> TokenStreamDecoder {
        TokenStreamDecoder(
            tokenizer: self, skippingControlTokens: skippingControlTokens, from: position)
    }

    /// Renders a conversation and turns it into ids.
    ///
    /// The rendered text is encoded with `addingSpecialTokens: false` because a
    /// chat template emits whatever framing the model wants; the two together
    /// would double it.
    ///
    /// - Parameter addingGenerationPrompt: Whether to end with the opening of
    ///   an assistant turn, which is what makes the model answer rather than
    ///   continue the last message.
    /// - Throws: ``TokenizerError/noChatTemplate`` when the model ships none.
    /// - Complexity: O(*n*) in the rendered text.
    public func encode(
        _ messages: [ChatMessage], addingGenerationPrompt: Bool = true
    ) throws(TokenizerError) -> [Int] {
        guard let chatTemplate else { throw TokenizerError.noChatTemplate }
        let text = try chatTemplate.render(messages, addingGenerationPrompt: addingGenerationPrompt)
        return encode(text, addingSpecialTokens: false)
    }
}
