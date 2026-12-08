/// Everything a generation needs beyond the prompt and the cache.
public struct GenerationOptions: Sendable {
    public var maximumTokens: Int

    public var policy: SamplingPolicy

    /// Applied to the logits before `policy` sees them, so truncation truncates the penalised distribution.
    public var penalties: RepetitionPenalties

    /// Added to the logits first, before the penalties: a ban (`-infinity`) holds under greedy choice and under every truncation.
    public var logitBias: LogitBias

    /// Applied after the repetition penalties, to the same logits.
    public var dry: DRYPenalty

    public var seed: UInt64

    public var stopTokens: Set<Int>

    /// Matched in token identifiers, not text — a tokenizer can spell the same string differently depending on context, so a text-level match can fail to match here.
    public var stopSequences: [[Int]]

    public var prefillChunk: Int

    /// `decodeBatch == 1` is exactly the old code path. Above 1, chaining only engages when nothing could change the answer: greedy policy, neutral penalties, no bias and no DRY, an invariant-or-no constraint, and no softcap.
    public var decodeBatch: Int
    /// `nil`: no log-probabilities. Otherwise the stream records each token's (`TokenStream.Iterator.lastLogprob`) with
    /// this many likeliest alternatives, and decodes one step a submission: a chained batch never brings its logits back.
    public var logprobs: Int?

    public init(
        maximumTokens: Int,
        policy: SamplingPolicy = .greedy,
        penalties: RepetitionPenalties = .none,
        seed: UInt64 = 0,
        stopTokens: Set<Int> = [],
        stopSequences: [[Int]] = [],
        prefillChunk: Int = 256,
        decodeBatch: Int = 8,
        logitBias: LogitBias = .none,
        dry: DRYPenalty = .none
    ) {
        self.decodeBatch = Swift.max(decodeBatch, 1)
        self.maximumTokens = maximumTokens
        self.policy = policy
        self.penalties = penalties
        self.logitBias = logitBias
        self.dry = dry
        self.seed = seed
        self.stopTokens = stopTokens
        self.stopSequences = stopSequences
        self.prefillChunk = Swift.max(prefillChunk, 1)
    }
}

/// Why a generation stopped.
public enum FinishReason: Sendable, Hashable {
    case stopToken(Int)

    case stopSequence([Int])

    case budgetReached

    case constraintSatisfied

    case cancelled

    public var isComplete: Bool {
        switch self {
            case .stopToken, .stopSequence, .constraintSatisfied: true
            case .budgetReached, .cancelled: false
        }
    }
}
