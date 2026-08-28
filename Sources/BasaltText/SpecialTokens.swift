public struct SpecialTokens: Sendable, Hashable {
    public let beginOfSequence: Int?

    public let endOfSequence: Int?

    public let padding: Int?

    public let unknown: Int?

    /// Every id that ends generation, as a set: instruction-tuned models routinely have several (Llama 3.2 declares `[128001, 128008, 128009]`; ChatML ends a turn on `<|im_end|>` and a document on `<|endoftext|>`).
    public let terminators: Set<Int>

    public let control: Set<Int>

    /// Stated by the file, not inferred: GGUF's `tokenizer.ggml.add_bos_token`, Hugging Face's `add_bos_token` — it differs between two models with the same architecture.
    public let prependsBeginOfSequence: Bool

    public let appendsEndOfSequence: Bool

    public init(
        beginOfSequence: Int? = nil,
        endOfSequence: Int? = nil,
        padding: Int? = nil,
        unknown: Int? = nil,
        terminators: Set<Int> = [],
        control: Set<Int> = [],
        prependsBeginOfSequence: Bool = false,
        appendsEndOfSequence: Bool = false
    ) {
        self.beginOfSequence = beginOfSequence
        self.endOfSequence = endOfSequence
        self.padding = padding
        self.unknown = unknown
        var everyTerminator = terminators
        if let endOfSequence { everyTerminator.insert(endOfSequence) }
        self.terminators = everyTerminator
        self.control = control
        self.prependsBeginOfSequence = prependsBeginOfSequence
        self.appendsEndOfSequence = appendsEndOfSequence
    }

    public func terminates(_ identifier: Int) -> Bool {
        terminators.contains(identifier)
    }

    /// llama.cpp carries the same literal list for the same reason (checkpoints often hold these without naming them in a `*_token_id` key); literals rather than a pattern, since a pattern would also match `<|end_header_id|>`, which doesn't end anything.
    static let endOfGenerationTexts: Set<String> = [
        "<|endoftext|>", "<|im_end|>", "<|end|>", "<end_of_turn>", "<|eot_id|>",
        "<|eom_id|>", "<|end_of_text|>", "<EOT>", "<｜end▁of▁sentence｜>", "<eos>",
    ]
}
