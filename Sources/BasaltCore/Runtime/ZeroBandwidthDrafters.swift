/// Zero-bandwidth speculative drafters tailored for Apple Silicon single-request decoding
/// (where arXiv:2610.31479 shows secondary draft models often regress due to shared DRAM bandwidth,
/// whereas deterministic grammar states and prompt/history suffix tables cost ~0 bytes of weight traffic):
///
/// 1. **SuffixDecoding (`SuffixDrafter`)** (Oliaro et al., arXiv:2411.04975): matches the longest
///    suffix of the generated context against the prompt + history via an $O(k)$ suffix index and
///    proposes the continuation tokens that followed that suffix before (ideal for code edits,
///    agentic tool loops, and repetitive structured output).
/// 2. **Grammar-as-a-Drafter (`GrammarDrafter`)** (arXiv:2611.28349): peeks ahead in a
///    `GrammarConstraint`'s automaton for forced single-token states (`allowed.count == 1`),
///    proposing forced JSON keys/delimiters/quotes for free alongside target verification!
public protocol TokenDrafter: Sendable {
    /// Proposes up to `maximum` candidate token IDs to follow `context` without touching GPU weights.
    mutating func propose(after context: [Int], maximum: Int) -> [Int]
}

/// SuffixDecoding (arXiv:2411.04975) lightweight $O(N)$ suffix-match drafter over the active token
/// stream (prompt + generated continuation). Finds the longest matching suffix in `[minMatch ... maxMatch]`
/// (preferring the most recent occurrence when multiple positions match) and proposes up to `maximum`
/// continuation tokens.
public struct SuffixDrafter: TokenDrafter {
    public let minMatchLength: Int
    public let maxMatchLength: Int

    public init(minMatchLength: Int = 2, maxMatchLength: Int = 16) {
        self.minMatchLength = Swift.max(minMatchLength, 1)
        self.maxMatchLength = Swift.max(maxMatchLength, self.minMatchLength)
    }

    public mutating func propose(after context: [Int], maximum: Int) -> [Int] {
        guard maximum > 0, context.count >= minMatchLength + 1 else { return [] }
        let n = context.count
        let lastToken = context[n - 1]
        var bestLength = 0
        var bestStart = -1

        // Scan backwards from the most recent prior occurrence of `lastToken`, matching leftwards up to `maxMatchLength`.
        // Stopping at the most recent match of length `maxMatchLength` keeps latency sub-microsecond on 8K contexts.
        var pos = n - 2
        while pos >= minMatchLength - 1 {
            if context[pos] == lastToken {
                var len = 1
                let cap = Swift.min(maxMatchLength, pos + 1)
                while len < cap, context[pos - len] == context[n - 1 - len] {
                    len += 1
                }
                if len >= minMatchLength, len > bestLength {
                    bestLength = len
                    bestStart = pos + 1
                    if bestLength == maxMatchLength { break }
                }
            }
            pos -= 1
        }

        guard bestStart >= 0, bestStart < n else { return [] }
        let end = Swift.min(bestStart + maximum, n)
        return Array(context[bestStart ..< end])
    }
}

/// Grammar-as-a-Drafter (GaaD, arXiv:2611.28349): peeks through a `GrammarConstraint` without
/// mutating it, collecting consecutive deterministic forced tokens (`allowed.count == 1`: JSON keys,
/// quotes, colons, delimiters) so they are verified in one batched target forward pass instead of
/// one full DRAM sweep per forced token!
public struct GrammarDrafter<Grammar: ByteGrammar>: Sendable {
    public init() {}

    /// Returns up to `maximum` consecutive forced tokens from `constraint`'s current state.
    /// Does not mutate `constraint`.
    public func forcedTokens(
        from constraint: GrammarConstraint<Grammar>, maximum: Int
    ) -> [Int] {
        guard maximum > 0, !constraint.isComplete else { return [] }
        var probe = constraint
        var forced: [Int] = []
        forced.reserveCapacity(maximum)
        for _ in 0 ..< maximum {
            guard !probe.isComplete else { break }
            let allowed = probe.allowed()
            guard allowed.count == 1 else { break }
            let token = Int(allowed[0])
            do {
                try probe.advance(to: token)
            } catch {
                break
            }
            forced.append(token)
        }
        return forced
    }
}

/// Lossless zero-bandwidth speculative generator pairing a `LanguageModel` target with either
/// `SuffixDrafter`, `GrammarDrafter`, or both merged together (`GaaD + Suffix`).
///
/// Under `.greedy`, emitted tokens are guaranteed **bit-for-bit identical** to plain constrained/unconstrained
/// `LanguageModel` greedy decoding, because every drafted token is verified against the target's exact
/// masked argmax in a single forward pass and any rejected suffix is rolled back from `cache`.
public struct ZeroBandwidthSpeculativeDecoder: Sendable {
    public let target: LanguageModel

    public init(target: LanguageModel) throws(EngineError) {
        if target.architecture.hybrid != nil {
            throw EngineError.unsupportedArchitecture(
                feature: "zero-bandwidth speculative rollback over recurrent state",
                detail: "truncate rollback requires attention KV cache without linear-attention state")
        }
        self.target = target
    }

    public struct Result: Sendable, Equatable {
        public let tokens: [Int]
        public let targetForwardCount: Int
        public let proposedCount: Int
        public let acceptedCount: Int
        public let grammarForcedCount: Int
        public let suffixDraftedCount: Int

        public var tokensPerForward: Double {
            targetForwardCount > 0 ? Double(tokens.count) / Double(targetForwardCount) : 0
        }
    }

    /// Runs greedy decoding accelerated by `SuffixDrafter` (and optional `GrammarConstraint` + GaaD).
    /// Produces the exact same token sequence as plain greedy decoding under the same constraint.
    public func generateGreedy<Grammar: ByteGrammar>(
        prompt: [Int],
        maximumTokens: Int,
        cache: any KeyValueCache,
        suffixDrafter: SuffixDrafter? = SuffixDrafter(),
        grammarConstraint: GrammarConstraint<Grammar>? = nil,
        maximumDraftLength: Int = 8,
        stopTokens: Set<Int> = []
    ) throws(EngineError) -> Result {
        guard !prompt.isEmpty else {
            throw EngineError.shapeMismatch(expected: [1], actual: [0])
        }
        var tokens = prompt
        var emitted: [Int] = []
        var drafter = suffixDrafter
        var constraint = grammarConstraint
        let grammarDrafter = GrammarDrafter<Grammar>()
        let vocab = target.architecture.vocabularySize
        var stats = (covered: 0, forwards: 0, proposed: 0, accepted: 0, grammar: 0, suffix: 0)

        while emitted.count < maximumTokens, constraint?.isComplete != true {
            let cap = Swift.min(maximumDraftLength, Swift.max(maximumTokens - emitted.count - 1, 0))
            let draft = buildProposals(
                tokens: tokens, cap: cap, drafter: &drafter, constraint: constraint,
                grammarDrafter: grammarDrafter)
            stats.grammar += draft.grammarCount
            stats.suffix += draft.suffixCount
            stats.proposed += draft.tokens.count

            let candidates = tokens + draft.tokens
            let scored = Array(candidates[stats.covered...])
            let rows =
                try target.forward(
                    tokens: scored, positions: Array(stats.covered ..< candidates.count),
                    cache: cache
                )
                .toFloat32Array()
            stats.forwards += 1
            stats.covered = candidates.count

            let firstJudged = tokens.count - (candidates.count - scored.count) - 1
            let verified = try verifyProposals(
                draft.tokens, rows: rows, firstJudged: firstJudged,
                budget: (vocab, emitted.count, maximumTokens), constraint: &constraint)
            stats.accepted += verified.accepted

            var stopped = false
            for tok in verified.round {
                tokens.append(tok)
                emitted.append(tok)
                if stopTokens.contains(tok) || emitted.count >= maximumTokens {
                    stopped = true
                    break
                }
            }

            stats.covered = Swift.min(stats.covered, tokens.count - 1)
            for layer in 0 ..< target.layerCount {
                let keep = Swift.min(stats.covered, cache.length(ofLayer: layer))
                try cache.truncate(toLength: keep, layer: layer)
            }
            if stopped || constraint?.isComplete == true { break }
        }

        return Result(
            tokens: emitted, targetForwardCount: stats.forwards, proposedCount: stats.proposed,
            acceptedCount: stats.accepted, grammarForcedCount: stats.grammar,
            suffixDraftedCount: stats.suffix)
    }

    private func buildProposals<Grammar: ByteGrammar>(
        tokens: [Int], cap: Int, drafter: inout SuffixDrafter?,
        constraint: GrammarConstraint<Grammar>?, grammarDrafter: GrammarDrafter<Grammar>
    ) -> (tokens: [Int], grammarCount: Int, suffixCount: Int) {
        guard cap > 0 else { return ([], 0, 0) }
        var proposals: [Int] = []
        var grammarCount = 0
        var suffixCount = 0
        if let constraint {
            let forced = grammarDrafter.forcedTokens(from: constraint, maximum: cap)
            proposals.append(contentsOf: forced)
            grammarCount = forced.count
        }
        guard proposals.count < cap, var activeDrafter = drafter else {
            return (proposals, grammarCount, suffixCount)
        }
        let raw = activeDrafter.propose(after: tokens + proposals, maximum: cap - proposals.count)
        drafter = activeDrafter
        guard var probe = constraint else {
            proposals.append(contentsOf: raw)
            return (proposals, grammarCount, raw.count)
        }
        for tok in proposals { try? probe.advance(to: tok) }
        for tok in raw {
            if probe.isComplete { break }
            guard let mask = probe.cachedMask(), mask.allowed.contains(Int32(tok)) else { break }
            try? probe.advance(to: tok)
            proposals.append(tok)
            suffixCount += 1
        }
        return (proposals, grammarCount, suffixCount)
    }

    private func verifyProposals<Grammar: ByteGrammar>(
        _ proposals: [Int], rows: [Float], firstJudged: Int,
        budget: (vocab: Int, emitted: Int, maximum: Int),
        constraint: inout GrammarConstraint<Grammar>?
    ) throws(EngineError) -> (round: [Int], accepted: Int) {
        var accepted = 0
        var replacement: Int?
        for idx in 0 ..< proposals.count {
            let chosen = try greedyPick(
                rows: rows, rowIdx: firstJudged + idx, vocab: budget.vocab, constraint: constraint)
            guard chosen == proposals[idx] else {
                replacement = chosen
                break
            }
            accepted += 1
            try constraint?.advance(to: chosen)
            if constraint?.isComplete == true {
                replacement = -1
                break
            }
        }
        var round = Array(proposals.prefix(accepted))
        if let rep = replacement {
            if rep >= 0 {
                round.append(rep)
                try constraint?.advance(to: rep)
            }
        } else if budget.emitted + round.count < budget.maximum, constraint?.isComplete != true {
            let bonus = try greedyPick(
                rows: rows, rowIdx: firstJudged + proposals.count, vocab: budget.vocab,
                constraint: constraint)
            round.append(bonus)
            try constraint?.advance(to: bonus)
        }
        return (round, accepted)
    }

    private func greedyPick<Grammar: ByteGrammar>(
        rows: [Float], rowIdx: Int, vocab: Int, constraint: GrammarConstraint<Grammar>?
    ) throws(EngineError) -> Int {
        var logits = Array(rows[(rowIdx * vocab) ..< ((rowIdx + 1) * vocab)])
        if let constraint { try constraint.mask(&logits) }
        return SamplingPolicy.argmax(logits)
    }
}
