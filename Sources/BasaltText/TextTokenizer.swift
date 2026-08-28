public protocol TextTokenizer: Sendable {
    var vocabularySize: Int { get }

    var specialTokens: SpecialTokens { get }

    var chatTemplate: ChatTemplate? { get }

    /// SentencePiece's `add_dummy_prefix` (llama.cpp's `add_space_prefix`): on for Llama/Mistral, off for Gemma; decoding removes it only at `DecodingPosition/documentStart`.
    var prefixesSpace: Bool { get }

    func encode(_ text: String, addingSpecialTokens: Bool) -> [Int]

    func appendBytes(of identifier: Int, to bytes: inout [UInt8])

    func token(for identifier: Int) -> String?

    func identifier(for token: String) -> Int?
}

extension TextTokenizer {
    public var prefixesSpace: Bool { false }

    public func encode(_ text: String) -> [Int] {
        encode(text, addingSpecialTokens: true)
    }

    /// Exact round trip (`decode(encode(text))` == `text`): nothing here is tidied except `prefixesSpace`, removed only at `DecodingPosition/documentStart` — llama.cpp's `remove_space` exactly; `transformers` does the same via a `Strip` stage at its decoder's end.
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
            prefixSpace.spend(on: &bytes)
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    public func streamDecoder(
        skippingControlTokens: Bool = true, from position: DecodingPosition = .documentStart
    ) -> TokenStreamDecoder {
        TokenStreamDecoder(
            tokenizer: self, skippingControlTokens: skippingControlTokens, from: position)
    }

    public func encode(
        _ messages: [ChatMessage], addingGenerationPrompt: Bool = true
    ) throws(TokenizerError) -> [Int] {
        guard let chatTemplate else { throw TokenizerError.noChatTemplate }
        let text = try chatTemplate.render(messages, addingGenerationPrompt: addingGenerationPrompt)
        return encode(text, addingSpecialTokens: false)
    }
}
