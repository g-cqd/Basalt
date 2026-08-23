/// The ids a generation loop must know about but never sees as text.
///
/// Every field is resolved from the checkpoint rather than defaulted, and the
/// ones a file does not state stay `nil`. A guessed end-of-sequence id is the
/// worst kind of wrong available here: the loop either never stops or stops on
/// a token that was ordinary text.
public struct SpecialTokens: Sendable, Hashable {
    /// Prepended to a prompt when ``prependsBeginOfSequence`` is set.
    public let beginOfSequence: Int?

    /// The id the file names as its end-of-sequence token. Always a member of
    /// ``terminators``.
    public let endOfSequence: Int?

    /// The padding id, which decode never emits and batching needs.
    public let padding: Int?

    /// The id substituted for text the vocabulary cannot spell. Absent for
    /// byte-level vocabularies, which can spell everything.
    public let unknown: Int?

    /// Every id that ends generation.
    ///
    /// A set rather than one id because instruction-tuned models routinely have
    /// several and stopping on only the one the file calls "the" EOS produces a
    /// model that runs past the end of its turn. Llama 3.2 declares
    /// `[128001, 128008, 128009]`; a ChatML model ends a turn on `<|im_end|>`
    /// and a document on `<|endoftext|>`. Resolved from every id the format
    /// names plus the control tokens whose text is one of the handful the
    /// ecosystem has standardised on.
    public let terminators: Set<Int>

    /// Every id whose text is markup rather than content — `<|im_start|>`,
    /// `<s>`, `<|eot_id|>`. What ``TextTokenizer/decode(_:skippingControlTokens:)``
    /// drops.
    public let control: Set<Int>

    /// Whether the model's own convention is to begin a sequence with
    /// ``beginOfSequence``. Stated by the file — GGUF's
    /// `tokenizer.ggml.add_bos_token`, Hugging Face's `add_bos_token` — because
    /// it differs between two models with the same architecture.
    public let prependsBeginOfSequence: Bool

    /// Whether the model's own convention is to end a sequence with
    /// ``endOfSequence``.
    public let appendsEndOfSequence: Bool

    /// - Parameter terminators: Additional ids that end generation.
    ///   ``endOfSequence`` is inserted whether or not it is listed, so the two
    ///   cannot disagree.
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

    /// Whether `identifier` ends generation.
    ///
    /// - Complexity: O(1).
    public func terminates(_ identifier: Int) -> Bool {
        terminators.contains(identifier)
    }

    /// Token texts every instruction-tuned family in circulation uses to end a
    /// turn, and which a checkpoint frequently holds *without* naming in a
    /// `*_token_id` key.
    ///
    /// llama.cpp carries the same list for the same reason. It is a list of
    /// literals rather than a pattern because a pattern would also match
    /// `<|end_header_id|>`, which does not end anything.
    static let endOfGenerationTexts: Set<String> = [
        "<|endoftext|>", "<|im_end|>", "<|end|>", "<end_of_turn>", "<|eot_id|>",
        "<|eom_id|>", "<|end_of_text|>", "<EOT>", "<｜end▁of▁sentence｜>", "<eos>",
    ]
}
