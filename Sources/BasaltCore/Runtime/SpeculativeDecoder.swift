/// Emits exactly what the target model alone would have (token-for-token under `.greedy`; same distribution, different random draws, under `.temperature`) — but only under `KeyValueCacheEviction.refuse` or an unwrapped rolling window, since a speculative round transiently holds up to `k` more positions than plain decode and a wrapped window would evict earlier, attending over a different past.
public struct SpeculativeDecoder: Sendable {
    /// The cheap proposer — correctness never depends on it, only speed.
    public let draft: LanguageModel

    public let target: LanguageModel

    public let policy: SamplingPolicy

    public let draftLength: DraftLengthPolicy

    /// Throws if the two models' vocabularies differ — otherwise a mismatch surfaces as a silent acceptance-rate collapse, not a configuration error.
    public init(
        draft: LanguageModel,
        target: LanguageModel,
        policy: SamplingPolicy = .greedy,
        draftLength: DraftLengthPolicy
    ) throws(EngineError) {
        // A rejected draft is un-written by cutting the caches back, which a recurrent state cannot do.
        for model in [draft, target] where model.architecture.hybrid != nil {
            throw EngineError.unsupportedArchitecture(
                feature: "speculative decoding over a recurrent state",
                detail:
                    "a rejected draft token is undone by truncating the cache, and the "
                    + "delta-rule state of a linear-attention block has folded the token in with "
                    + "no way to take it back")
        }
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

    /// `draftCache` and `targetCache` must each be shaped for their own model — the draft's may cover fewer blocks.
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

        // Absolute positions the caches hold — tracked here, not read back, because a cache reports *resident* positions and eviction makes the two differ.
        var targetCovered = 0
        var draftCovered = 0

        let started = ContinuousClock.now
        while emitted.count < maximumTokens {
            let length = Swift.min(
                policyState.draftLength, maximumTokens - emitted.count - 1)

            var proposals: [Int] = []
            var draftDistributions: [[Float]] = []
            if length > 0 {
                let drafting = ContinuousClock.now
                (proposals, draftDistributions) = try propose(
                    length, after: tokens, covered: &draftCovered, cache: draftCache,
                    using: &generator)
                statistics.draftSeconds += (ContinuousClock.now - drafting).seconds
                statistics.draftForwardCount += length
            }

            let verifying = ContinuousClock.now
            let candidates = tokens + proposals
            let (rows, firstJudged, scoredCount) = try scoreTargetBatch(
                tokens: tokens, proposals: proposals, targetCovered: targetCovered,
                targetCache: targetCache)
            statistics.targetSeconds += (ContinuousClock.now - verifying).seconds
            statistics.targetForwardCount += 1
            statistics.verifiedPositionCount += scoredCount
            targetCovered = candidates.count

            let (accepted, extra) = judgeProposals(
                proposals, draftDistributions: draftDistributions,
                rows: rows, firstJudged: firstJudged, using: &generator)
            statistics.proposedCount += proposals.count
            statistics.acceptedCount += accepted
            policyState.observe(accepted: accepted, proposed: proposals.count)

            let round = Array(proposals.prefix(accepted)) + [extra]

            // A round emits a burst, so a stop token can land mid-burst — checking only the last token would run up to k tokens past the stop.
            let stopped = Self.emit(
                round, onto: &tokens, emitted: &emitted, limit: maximumTokens, stoppingAt: stopTokens)

            // Everything past the accepted prefix was written by discarded proposals, and the replacement hasn't been run through either model yet — both caches must roll back.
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

    /// `length` draft tokens, each sampled from the draft's distribution after the ones before it; `covered` is how
    /// far the draft's cache has been fed, and advances as it is.
    private func propose(
        _ length: Int, after tokens: [Int], covered draftCovered: inout Int,
        cache draftCache: any KeyValueCache, using generator: inout SeededGenerator
    ) throws(EngineError) -> (proposals: [Int], distributions: [[Float]]) {
        var proposals: [Int] = []
        var draftDistributions: [[Float]] = []
        let isGreedy: Bool = if case .greedy = policy { true } else { false }
        for _ in 0 ..< length {
            let fed = tokens.count + proposals.count
            let pending = Array((tokens + proposals)[draftCovered ..< fed])
            let logits = try draft.logitsOfLastPosition(
                tokens: pending, positions: Array(draftCovered ..< fed), cache: draftCache)
            draftCovered = fed
            if isGreedy {
                proposals.append(SamplingPolicy.argmax(logits))
            } else {
                let distribution = policy.distribution(from: logits)
                proposals.append(SamplingPolicy.draw(from: distribution, using: &generator))
                draftDistributions.append(distribution)
            }
        }
        return (proposals, draftDistributions)
    }

    private func scoreTargetBatch(
        tokens: [Int], proposals: [Int], targetCovered: Int, targetCache: any KeyValueCache
    ) throws(EngineError) -> (rows: [Float], firstJudged: Int, scoredCount: Int) {
        let candidates = tokens + proposals
        let scored = Array(candidates[targetCovered...])
        if targetCovered == 0, proposals.isEmpty, scored.count > 1 {
            let rows = try target.logitsOfLastPosition(
                tokens: scored, positions: Array(0 ..< scored.count), cache: targetCache)
            return (rows, 0, scored.count)
        }
        if targetCovered == 0, scored.count > proposals.count + 1 {
            let prefixLen = tokens.count - 1
            _ = try target.logitsOfLastPosition(
                tokens: Array(tokens[0 ..< prefixLen]),
                positions: Array(0 ..< prefixLen),
                cache: targetCache)
            let tail = Array(candidates[prefixLen...])
            let rows =
                try target.forward(
                    tokens: tail, positions: Array(prefixLen ..< candidates.count),
                    cache: targetCache
                )
                .toFloat32Array()
            return (rows, 0, scored.count)
        }
        let rows =
            try target.forward(
                tokens: scored, positions: Array(targetCovered ..< candidates.count),
                cache: targetCache
            )
            .toFloat32Array()
        return (rows, tokens.count - (candidates.count - scored.count) - 1, scored.count)
    }

    private func judgeProposals(
        _ proposals: [Int],
        draftDistributions: [[Float]],
        rows: [Float],
        firstJudged: Int,
        using generator: inout SeededGenerator
    ) -> (accepted: Int, extra: Int) {
        let vocabulary = target.architecture.vocabularySize
        var accepted = 0
        if case .greedy = policy {
            for index in 0 ..< proposals.count {
                let rowStart = (firstJudged + index) * vocabulary
                let chosen = Self.argmaxSlice(rows, offset: rowStart, count: vocabulary)
                guard chosen == proposals[index] else { return (accepted, chosen) }
                accepted += 1
            }
            let bonusStart = (firstJudged + proposals.count) * vocabulary
            return (accepted, Self.argmaxSlice(rows, offset: bonusStart, count: vocabulary))
        }

        func distribution(judging index: Int) -> [Float] {
            let row = firstJudged + index
            return policy.distribution(
                from: Array(rows[(row * vocabulary) ..< ((row + 1) * vocabulary)]))
        }
        for index in 0 ..< proposals.count {
            let verdict = verifySpeculativeProposal(
                proposals[index], draft: draftDistributions[index],
                target: distribution(judging: index), using: &generator)
            switch verdict {
                case .accepted:
                    accepted += 1
                case .rejected(let token):
                    return (accepted, token)
            }
        }
        let bonus = SamplingPolicy.draw(
            from: distribution(judging: proposals.count), using: &generator)
        return (accepted, bonus)
    }

    private static func argmaxSlice(_ rows: [Float], offset: Int, count: Int) -> Int {
        guard count > 0 else { return 0 }
        var bestIndex = 0
        var bestValue = rows[offset]
        for i in 1 ..< count {
            let v = rows[offset + i]
            if v > bestValue {
                bestValue = v
                bestIndex = i
            }
        }
        return bestIndex
    }

    /// Appends a round's tokens up to `limit`, and reports whether one of them was a stop token.
    private static func emit(
        _ round: [Int], onto tokens: inout [Int], emitted: inout [Int], limit: Int,
        stoppingAt stopTokens: Set<Int>
    ) -> Bool {
        for token in round {
            guard emitted.count < limit else { break }
            tokens.append(token)
            emitted.append(token)
            if stopTokens.contains(token) { return true }
        }
        return false
    }

    /// Two gotchas: `truncate(toLength:layer:)` counts *resident* positions, not absolute (a cache that has evicted offsets by its evicted count); and a draft built from a block prefix has permanently-empty layers past its depth, which the whole-cache `truncate(toLength:)` would incorrectly refuse, so this uses the per-layer form instead.
    private func truncate(
        _ cache: any KeyValueCache, layers: Int, toAbsolute absolute: Int
    ) throws(EngineError) {
        let evicted = cache.evictedCount(ofLayer: 0)
        let resident = Swift.max(absolute - evicted, 0)
        let slotCount = Swift.min(layers, cache.layerCount)
        for layer in 0 ..< slotCount where resident < cache.length(ofLayer: layer) {
            try cache.truncate(toLength: resident, layer: layer)
        }
    }
}

/// What a speculative generation produced and what it cost.
public struct SpeculativeGeneration: Sendable {
    public let tokens: [Int]

    public struct Counters: Sendable {
        public var proposedCount = 0
        public var acceptedCount = 0
        public var targetForwardCount = 0
        public var draftForwardCount = 0
        public var verifiedPositionCount = 0
        public var targetSeconds = 0.0
        public var draftSeconds = 0.0

        public init() {}
    }

    public let counters: Counters

    public let duration: Double

    public let finalAcceptanceEstimate: Double

    public init(
        tokens: [Int], counters: Counters, duration: Double, finalAcceptanceEstimate: Double
    ) {
        self.tokens = tokens
        self.counters = counters
        self.duration = duration
        self.finalAcceptanceEstimate = finalAcceptanceEstimate
    }

    /// `nil` when nothing was proposed (the adaptive policy can turn speculation off) — reporting 0% there would misleadingly imply speculation ran and failed.
    public var acceptanceRate: Double? {
        counters.proposedCount > 0
            ? Double(counters.acceptedCount) / Double(counters.proposedCount) : nil
    }

    /// Emitted tokens per wall-clock second — `duration` includes prompt processing, so this is not a pure decode-only rate.
    public var tokensPerSecond: Double {
        duration > 0 ? Double(tokens.count) / duration : 0
    }

    public var tokensPerTargetForward: Double {
        counters.targetForwardCount > 0
            ? Double(tokens.count) / Double(counters.targetForwardCount) : 0
    }
}

extension Duration {
    var seconds: Double {
        Double(components.seconds) + Double(components.attoseconds) * 1e-18
    }
}
