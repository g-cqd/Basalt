/// What a plain autoregressive generation produced and what it cost.
///
/// Deliberately the same shape of report as ``SpeculativeGeneration``, because
/// the only honest way to claim speculation is faster is to compare the two on
/// the same model, the same prompt and the same machine — and a comparison is
/// only as good as the fact that both sides counted the same things.
public struct Generation: Sendable {
    /// Tokens emitted beyond the prompt.
    public let tokens: [Int]

    /// Wall-clock seconds, prefill included.
    public let duration: Double

    /// Passes over the model's weights. One per token after the prefill, which
    /// is exactly the quantity speculation exists to reduce.
    public let forwardCount: Int

    public init(tokens: [Int], duration: Double, forwardCount: Int) {
        self.tokens = tokens
        self.duration = duration
        self.forwardCount = forwardCount
    }

    public var tokensPerSecond: Double {
        duration > 0 ? Double(tokens.count) / duration : 0
    }

    /// Tokens emitted per pass over the weights — always 1 for plain decode.
    ///
    /// Stated rather than assumed so that the speculative figure has something
    /// to be a ratio *of*. This is the number the memory roof bounds: one token
    /// per read of the model, and no kernel can change it.
    public var tokensPerForward: Double {
        forwardCount > 0 ? Double(tokens.count) / Double(forwardCount) : 0
    }
}

extension LanguageModel {
    /// Generates one token at a time, the ordinary way.
    ///
    /// The baseline every speculation claim is measured against, and the
    /// reference implementation the equivalence proof compares against — so it
    /// is written to be obviously right rather than fast, in the same spirit as
    /// ``ReferenceBackend``. It shares no code with ``SpeculativeDecoder``
    /// beyond the sampler, which is what makes agreeing with it evidence.
    ///
    /// - Parameters:
    ///   - prompt: tokens to condition on, at least one.
    ///   - maximumTokens: tokens to emit beyond the prompt.
    ///   - cache: this sequence's cache. Reused across steps, which is the
    ///     whole reason decode is bandwidth-bound rather than quadratic.
    ///   - policy: how logits become a token.
    ///   - seed: the random stream. Irrelevant under
    ///     ``SamplingPolicy/greedy``, which consumes no randomness that can
    ///     change its answer.
    ///   - stopTokens: identifiers that end the generation when emitted.
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` for an empty
    ///   prompt, and whatever a forward pass or a cache throws.
    /// - Complexity: one forward pass per emitted token. The pass reads every
    ///   weight, so at batch one this is bounded below by the model's size over
    ///   the machine's memory bandwidth and by nothing else.
    public func generate(
        prompt: [Int],
        maximumTokens: Int,
        cache: any KeyValueCache,
        policy: SamplingPolicy = .greedy,
        seed: UInt64 = 0,
        stopTokens: Set<Int> = []
    ) throws(EngineError) -> Generation {
        guard !prompt.isEmpty else {
            throw EngineError.shapeMismatch(expected: [1], actual: [0])
        }
        var generator = SeededGenerator(seed: seed)
        var tokens = prompt
        var emitted: [Int] = []
        var covered = 0
        var forwards = 0

        let started = ContinuousClock.now
        while emitted.count < maximumTokens {
            let logits = try logitsOfLastPosition(
                tokens: Array(tokens[covered...]),
                positions: Array(covered..<tokens.count), cache: cache)
            covered = tokens.count
            forwards += 1
            let token = SamplingPolicy.draw(
                from: policy.distribution(from: logits), using: &generator)
            tokens.append(token)
            emitted.append(token)
            if stopTokens.contains(token) { break }
        }
        return Generation(
            tokens: emitted, duration: (ContinuousClock.now - started).seconds,
            forwardCount: forwards)
    }
}
