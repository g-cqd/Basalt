/// What a plain autoregressive generation produced and what it cost. Deliberately the same shape of report as ``SpeculativeGeneration``, since the only honest way to claim speculation is faster is to compare both on the same model, prompt and machine.
public struct Generation: Sendable {
    /// Tokens emitted beyond the prompt.
    public let tokens: [Int]

    /// Wall-clock seconds, prefill included.
    public let duration: Double

    public let forwardCount: Int

    public init(tokens: [Int], duration: Double, forwardCount: Int) {
        self.tokens = tokens
        self.duration = duration
        self.forwardCount = forwardCount
    }

    public var tokensPerSecond: Double {
        duration > 0 ? Double(tokens.count) / duration : 0
    }

    /// Stated rather than assumed (always 1 here) so the speculative figure has something to be a ratio of.
    public var tokensPerForward: Double {
        forwardCount > 0 ? Double(tokens.count) / Double(forwardCount) : 0
    }
}

extension LanguageModel {
    /// The reference implementation every speculation claim is measured against — written to be obviously right rather than fast, sharing no code with ``SpeculativeDecoder`` beyond the sampler, which is what makes agreeing with it evidence. `cache` is reused across steps, which is the whole reason decode is bandwidth-bound rather than quadratic.
    /// `cache` must be empty and exclusively used by this generation. A non-empty cache throws `EngineError.cacheNotEmpty`; call `reset()` before starting another sequence.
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
        try cache.requireEmptyForGeneration()
        var generator = SeededGenerator(seed: seed)
        var tokens = prompt
        var emitted: [Int] = []
        var covered = 0
        var forwards = 0

        let started = ContinuousClock.now
        while emitted.count < maximumTokens {
            let logits = try logitsOfLastPosition(
                tokens: Array(tokens[covered...]),
                positions: Array(covered ..< tokens.count), cache: cache)
            covered = tokens.count
            forwards += 1
            let token = policy.token(from: logits, using: &generator)
            tokens.append(token)
            emitted.append(token)
            if stopTokens.contains(token) { break }
        }
        return Generation(
            tokens: emitted, duration: (ContinuousClock.now - started).seconds,
            forwardCount: forwards)
    }
}
