/// Generates with a cheap draft model proposing and an expensive target model
/// verifying, emitting exactly what the target alone would have emitted.
///
/// **The physical argument.** Decode at batch one is bandwidth-bound: measured
/// on this machine it runs at 96-104% of the memory roof, so no kernel can make
/// it faster — the roof is bytes per second and every serious engine is already
/// on it. But the roof is per *weight read*, not per token. A target model asked
/// to verify `k + 1` positions at once reads its weights **once** and scores all
/// of them, so the accepted tokens per weight-read rise with the acceptance
/// rate. That is the only way past single-stream decode that does not violate
/// physics, and it is why this type exists.
///
/// **What is guaranteed, stated precisely.** Every emitted token is drawn from
/// exactly the distribution the target model alone would have produced at that
/// position — see ``verifySpeculativeProposal(_:draft:target:using:)`` for the
/// two-line proof. A speculative decoder that changes the output distribution is
/// a bug, not an optimisation.
///
/// The consequence differs by policy, and conflating the two is the usual way
/// this claim gets overstated:
///
/// - Under ``SamplingPolicy/greedy`` the guarantee is **token-for-token
///   identity**. Nothing in the round is random: the draft draws from a
///   one-hot distribution, the acceptance probability is exactly 0 or 1 so the
///   coin cannot matter, and a rejection's residual is a one-hot at the
///   target's own choice. The equivalence suite asserts this directly.
/// - Under ``SamplingPolicy/temperature(_:)`` the guarantee is **equality of
///   distributions**, not of sequences. It cannot be identity: a speculative
///   round consumes a different number of draws from the stream than plain
///   decode does, so two runs at the same seed diverge after the first
///   rejection while both remain correct samples. The suite proves this the
///   only way it can be proved — by evaluating the identity exactly, and by
///   sampling.
///
/// ### What the two caches must be
/// Both models keep their own cache and both are rolled back together, because
/// both wrote positions that a rejection discards. Two constraints follow, and
/// the second is easy to get wrong:
///
/// - The caches must be sized for their own models. The draft's may be shallower.
/// - **Eviction changes what is guaranteed.** A speculative round transiently
///   holds up to `k` more positions than plain decode would at the same point,
///   so a rolling window can be pushed over its capacity *earlier* than plain
///   decode would push it, and the two runs then attend over different pasts.
///   The equivalence claim therefore holds for
///   ``KeyValueCacheEviction/refuse`` and, for a rolling window, only while the
///   window has not wrapped. That is a real limitation and is stated rather
///   than hidden.
///
/// ### Concurrency
/// A `Sendable` value. The mutable state of a generation — the caches, the
/// random stream, the adaptive policy — is passed in or lives on the stack of
/// ``generate(prompt:maximumTokens:draftCache:targetCache:seed:stopTokens:)``,
/// so one decoder may drive several sequences at once given separate caches.
public struct SpeculativeDecoder: Sendable {
    /// The cheap proposer. Correctness does not depend on it in any way; only
    /// speed does.
    public let draft: LanguageModel

    /// The model whose output this reproduces exactly.
    public let target: LanguageModel

    /// How both models turn logits into a distribution.
    public let policy: SamplingPolicy

    /// How many tokens to propose, and when to stop proposing.
    public let draftLength: DraftLengthPolicy

    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` when the two
    ///   models disagree about the vocabulary. A draft that cannot name the same
    ///   tokens as the target cannot propose to it, and the failure would
    ///   otherwise appear as a plausible-looking collapse in the acceptance
    ///   rate rather than as a configuration error.
    public init(
        draft: LanguageModel,
        target: LanguageModel,
        policy: SamplingPolicy = .greedy,
        draftLength: DraftLengthPolicy
    ) throws(EngineError) {
        guard draft.architecture.vocabularySize == target.architecture.vocabularySize else {
            throw EngineError.shapeMismatch(
                expected: [target.architecture.vocabularySize],
                actual: [draft.architecture.vocabularySize])
        }
        self.draft = draft
        self.target = target
        self.policy = policy
        self.draftLength = draftLength
    }

    /// Runs a generation and reports what it cost.
    ///
    /// - Parameters:
    ///   - prompt: the tokens to condition on. Must not be empty — there is no
    ///     distribution to sample from before at least one token has been run.
    ///   - maximumTokens: how many tokens to emit beyond the prompt.
    ///   - draftCache: the draft's cache, covering the draft's blocks.
    ///   - targetCache: the target's cache, covering the target's blocks.
    ///   - seed: the random stream. Two runs with the same seed, policy and
    ///     prompt emit the same tokens.
    ///   - stopTokens: identifiers that end the generation when emitted.
    /// - Returns: the emitted tokens and the measured counters behind them.
    /// - Throws: whatever a forward pass or a cache throws.
    /// - Complexity: per round, one target pass over `k + 1` positions and `k`
    ///   single-token draft passes.
    public func generate(
        prompt: [Int],
        maximumTokens: Int,
        draftCache: any KeyValueCache,
        targetCache: any KeyValueCache,
        seed: UInt64 = 0,
        stopTokens: Set<Int> = []
    ) throws(EngineError) -> SpeculativeGeneration {
        guard !prompt.isEmpty else {
            throw EngineError.shapeMismatch(expected: [1], actual: [0])
        }
        var generator = SeededGenerator(seed: seed)
        var policyState = draftLength
        var tokens = prompt
        var emitted: [Int] = []
        var statistics = SpeculativeGeneration.Counters()

        // Positions the caches already hold, in *absolute* terms. Tracked here
        // rather than read back from the caches because a cache reports resident
        // positions and eviction makes the two differ.
        var targetCovered = 0
        var draftCovered = 0

        let started = ContinuousClock.now
        while emitted.count < maximumTokens {
            let length = Swift.min(
                policyState.draftLength, maximumTokens - emitted.count - 1)

            // --- Propose ---
            var proposals: [Int] = []
            var draftDistributions: [[Float]] = []
            if length > 0 {
                let drafting = ContinuousClock.now
                for _ in 0..<length {
                    let fed = tokens.count + proposals.count
                    let pending = Array((tokens + proposals)[draftCovered..<fed])
                    let logits = try draft.logitsOfLastPosition(
                        tokens: pending, positions: Array(draftCovered..<fed), cache: draftCache)
                    draftCovered = fed
                    let distribution = policy.distribution(from: logits)
                    proposals.append(SamplingPolicy.draw(from: distribution, using: &generator))
                    draftDistributions.append(distribution)
                }
                statistics.draftSeconds += (ContinuousClock.now - drafting).seconds
                statistics.draftForwardCount += length
            }

            // --- Verify, in one pass over the target's weights ---
            let verifying = ContinuousClock.now
            let candidates = tokens + proposals
            let scored = Array(candidates[targetCovered...])
            let rows = try target.forward(
                tokens: scored, positions: Array(targetCovered..<candidates.count),
                cache: targetCache
            ).toFloat32Array()
            statistics.targetSeconds += (ContinuousClock.now - verifying).seconds
            statistics.targetForwardCount += 1
            statistics.verifiedPositionCount += scored.count
            targetCovered = candidates.count

            // Row `i` of `scored` predicts the token after `candidates[targetOffset + i]`,
            // so the distribution that judges proposal `j` is the row for the
            // token immediately before it.
            let vocabulary = target.architecture.vocabularySize
            let firstJudged = tokens.count - (candidates.count - scored.count) - 1
            func distribution(judging index: Int) -> [Float] {
                let row = firstJudged + index
                return policy.distribution(
                    from: Array(rows[(row * vocabulary)..<((row + 1) * vocabulary)]))
            }

            // --- Accept the longest prefix the target agrees with ---
            var accepted = 0
            var replacement: Int?
            for index in 0..<proposals.count {
                let verdict = verifySpeculativeProposal(
                    proposals[index], draft: draftDistributions[index],
                    target: distribution(judging: index), using: &generator)
                switch verdict {
                case .accepted:
                    accepted += 1
                case .rejected(let token):
                    replacement = token
                }
                if replacement != nil { break }
            }
            statistics.proposedCount += proposals.count
            statistics.acceptedCount += accepted
            policyState.observe(accepted: accepted, proposed: proposals.count)

            // The bonus token: when every proposal survived, the verification
            // pass already scored the position after the last one, so a token
            // arrives free. This is why a round never emits fewer tokens than
            // plain decode, whatever the acceptance rate.
            let extra =
                replacement ?? SamplingPolicy.draw(
                    from: distribution(judging: proposals.count), using: &generator)
            let round = Array(proposals.prefix(accepted)) + [extra]

            // A round emits a burst, so a stop token can land in the middle of
            // one. Checking only the burst's last token would run past the stop
            // by up to `k` tokens — invisible in a benchmark and very visible to
            // whoever gets the extra text.
            var stopped = false
            for token in round {
                guard emitted.count < maximumTokens else { break }
                tokens.append(token)
                emitted.append(token)
                if stopTokens.contains(token) {
                    stopped = true
                    break
                }
            }

            // --- Roll both caches back to the accepted prefix ---
            // Everything past it was written from proposals the target
            // discarded, and the replacement token has not been run through
            // either model yet.
            targetCovered = Swift.min(targetCovered, tokens.count - 1)
            draftCovered = Swift.min(draftCovered, targetCovered)
            try truncate(targetCache, layers: target.layerCount, toAbsolute: targetCovered)
            try truncate(draftCache, layers: draft.layerCount, toAbsolute: draftCovered)

            if stopped { break }
        }

        return SpeculativeGeneration(
            tokens: emitted, counters: statistics,
            duration: (ContinuousClock.now - started).seconds,
            finalAcceptanceEstimate: policyState.acceptanceRate)
    }

    /// Rolls a cache back to an absolute position count, for the layers a model
    /// actually wrote.
    ///
    /// Two conversions, and both are places a caller gets caught:
    ///
    /// - **Absolute to resident.** ``KeyValueCache/truncate(toLength:layer:)``
    ///   counts what is *resident*, and a cache that has evicted holds absolute
    ///   positions `evicted ..< evicted + resident`.
    /// - **Layers written, not layers allocated.** A draft built from a prefix
    ///   of the blocks is given a cache shaped for the whole checkpoint, so the
    ///   layers past the draft's depth are permanently empty. The whole-cache
    ///   ``KeyValueCache/truncate(toLength:)`` refuses in that case — correctly,
    ///   since it cannot know an empty layer is empty on purpose — so the
    ///   per-layer form is used over the range that was written.
    ///
    /// - Complexity: O(*layers*).
    private func truncate(
        _ cache: any KeyValueCache, layers: Int, toAbsolute absolute: Int
    ) throws(EngineError) {
        let evicted = cache.evictedCount(ofLayer: 0)
        let resident = Swift.max(absolute - evicted, 0)
        for layer in 0..<layers where resident < cache.length(ofLayer: layer) {
            try cache.truncate(toLength: resident, layer: layer)
        }
    }
}

/// What a speculative generation produced and what it cost.
///
/// The counters are the point. A speculative decoder that cannot report its
/// acceptance rate cannot be tuned, and one that reports only tokens per second
/// cannot be compared against plain decode on the same machine — so both the
/// numerator and the denominator are carried separately.
public struct SpeculativeGeneration: Sendable {
    /// Tokens emitted beyond the prompt.
    public let tokens: [Int]

    /// Raw tallies, kept apart from the rates derived from them.
    public struct Counters: Sendable {
        public var proposedCount = 0
        public var acceptedCount = 0
        public var targetForwardCount = 0
        public var draftForwardCount = 0
        /// Positions the target scored, summed over rounds. The denominator of
        /// accepted-tokens-per-weight-read.
        public var verifiedPositionCount = 0
        public var targetSeconds = 0.0
        public var draftSeconds = 0.0

        public init() {}
    }

    public let counters: Counters

    /// Wall-clock seconds for the whole generation, prompt included.
    public let duration: Double

    /// Where the adaptive policy's estimate ended up.
    public let finalAcceptanceEstimate: Double

    public init(
        tokens: [Int], counters: Counters, duration: Double, finalAcceptanceEstimate: Double
    ) {
        self.tokens = tokens
        self.counters = counters
        self.duration = duration
        self.finalAcceptanceEstimate = finalAcceptanceEstimate
    }

    /// Proposals the target kept, over proposals made.
    ///
    /// `nil` when nothing was proposed, which is a real outcome: the adaptive
    /// policy turns speculation off when it does not pay, and reporting 0%
    /// acceptance for a run that never speculated would be a lie.
    public var acceptanceRate: Double? {
        counters.proposedCount > 0
            ? Double(counters.acceptedCount) / Double(counters.proposedCount) : nil
    }

    /// The headline: emitted tokens per wall-clock second.
    public var tokensPerSecond: Double {
        duration > 0 ? Double(tokens.count) / duration : 0
    }

    /// Tokens emitted per pass over the target's weights.
    ///
    /// The figure that is not a wall-clock measurement and so does not depend on
    /// this engine's backend: it is exactly the ratio by which speculation beats
    /// plain decode on a machine where the weight read dominates, which is every
    /// machine running a model that does not fit in cache.
    public var tokensPerTargetForward: Double {
        counters.targetForwardCount > 0
            ? Double(tokens.count) / Double(counters.targetForwardCount) : 0
    }
}

extension Duration {
    /// Seconds as a `Double`, for arithmetic that does not need attoseconds.
    var seconds: Double {
        Double(components.seconds) + Double(components.attoseconds) * 1e-18
    }
}
