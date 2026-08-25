/// Everything a generation needs beyond the prompt and the cache.
///
/// Gathered into one value rather than spread over a parameter list because a
/// generation's settings are a thing a caller stores, compares and logs — a
/// reproduction of a bad answer needs the seed *and* the policy *and* the
/// penalties, and a signature that took eight arguments would be reproduced by
/// remembering seven of them.
public struct GenerationOptions: Sendable {
    /// The most tokens to emit beyond the prompt.
    ///
    /// Required rather than defaulted to something large: an unbounded
    /// generation against a model that will not stop is a hang, and the caller
    /// is the only one who knows what "too long" means for its screen.
    public var maximumTokens: Int

    /// How a logit row becomes a token.
    public var policy: SamplingPolicy

    /// How the recent past is discouraged. Applied to the logits *before* the
    /// policy sees them, so a truncation truncates the penalised distribution.
    public var penalties: RepetitionPenalties

    /// The random stream. Two runs with the same seed, prompt and options emit
    /// the same tokens; under ``SamplingPolicy/greedy`` this is irrelevant
    /// because nothing random can change the answer.
    public var seed: UInt64

    /// Identifiers that end the generation. The stop token is emitted and then
    /// the stream finishes, matching ``LanguageModel/generate(prompt:maximumTokens:cache:policy:seed:stopTokens:)``
    /// so that the two can be compared token for token.
    public var stopTokens: Set<Int>

    /// Identifier sequences that end the generation when the emitted tail
    /// matches one.
    ///
    /// **In token identifiers, not in text**, because this package never sees
    /// text. That is a real limitation and it is the caller's to manage: a stop
    /// *string* has to be tokenised to be used here, and a tokenizer may spell
    /// the same string differently depending on what precedes it — so a stop
    /// string that would match in text can fail to match as identifiers. A
    /// caller that needs text-level stopping should detokenise and check there,
    /// and use this for the case it is exact for: sequences it has itself seen
    /// the model emit.
    public var stopSequences: [[Int]]

    /// How many prompt tokens to feed the model at once.
    ///
    /// A long prompt fed in one call allocates one batch of activations
    /// proportional to its length at every layer, and holds them all live. Fed
    /// in chunks it allocates one chunk's worth and reuses it, at the cost of
    /// one extra output projection per chunk — which is a few tenths of a
    /// percent of a chunk's work. The chunk is also the longest interval a
    /// generation runs without yielding, so it is what bounds how promptly
    /// cancellation is noticed during a prefill.
    public var prefillChunk: Int

    /// How many decode steps to compute per submission.
    ///
    /// **What this buys, and what it costs.** A submission's round trip —
    /// commit to GPU start, GPU end to the calling thread waking — was measured
    /// at ~460 µs on this machine against a device time of 4.05 ms, and it is
    /// paid once per submission whatever is in one. Computing eight steps in one
    /// submission pays it once for eight tokens rather than eight times. The
    /// cost is granularity: the tokens still arrive one per `next()`, but they
    /// are *computed* in batches, so a cancellation is noticed at the end of a
    /// batch rather than at the end of a step.
    ///
    /// **One is not merely equivalent to the old behaviour, it is the old code.**
    /// Chaining is a different path, taken only when this is above one and only
    /// when nothing the host used to do to a logit row could change the answer:
    /// greedy policy, neutral penalties, an invariant constraint or none, and a
    /// checkpoint that does not softcap. Everything else decodes one step at a
    /// time exactly as it did.
    ///
    /// The effective width is this and no more than what the decoder was
    /// prepared for — see ``LanguageModel/preparingDecode(over:chaining:)``.
    public var decodeBatch: Int

    public init(
        maximumTokens: Int,
        policy: SamplingPolicy = .greedy,
        penalties: RepetitionPenalties = .none,
        seed: UInt64 = 0,
        stopTokens: Set<Int> = [],
        stopSequences: [[Int]] = [],
        prefillChunk: Int = 256,
        decodeBatch: Int = 8
    ) {
        self.decodeBatch = Swift.max(decodeBatch, 1)
        self.maximumTokens = maximumTokens
        self.policy = policy
        self.penalties = penalties
        self.seed = seed
        self.stopTokens = stopTokens
        self.stopSequences = stopSequences
        self.prefillChunk = Swift.max(prefillChunk, 1)
    }
}

/// Why a generation stopped.
///
/// Every way a stream can end, named. A caller that only sees the tokens cannot
/// tell "the model finished its sentence" from "it ran out of budget half way
/// through a word" from "the user navigated away", and those want three
/// different things in a user interface.
public enum FinishReason: Sendable, Hashable {
    /// The model emitted one of ``GenerationOptions/stopTokens``.
    case stopToken(Int)

    /// The emitted tail matched one of ``GenerationOptions/stopSequences``.
    case stopSequence([Int])

    /// ``GenerationOptions/maximumTokens`` were emitted.
    case budgetReached

    /// A ``DecodingConstraint`` reported the document complete. The strongest
    /// of the reasons: it means exactly what was asked for was produced, and
    /// nothing after it.
    case constraintSatisfied

    /// The consuming task was cancelled. Distinct from every other reason
    /// because the tokens so far are a *prefix* of an answer rather than an
    /// answer.
    case cancelled

    /// Whether the generation produced everything it was going to.
    public var isComplete: Bool {
        switch self {
        case .stopToken, .stopSequence, .constraintSatisfied: true
        case .budgetReached, .cancelled: false
        }
    }
}
