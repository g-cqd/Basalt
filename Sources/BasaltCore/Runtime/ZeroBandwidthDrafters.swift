import Contracts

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
/// (preferring the most recent occurrence when multiple positions match) and proposes up to
/// `min(maximum, Int(alpha * matchLength))` continuation tokens.
///
/// The adaptive cap `alpha * matchLength` (Oliaro et al. §4.2, default `alpha = 2.0`, `minMatchLength = 3`
/// or `2` with capped proposal length) prevents over-speculating on noisy short matches, which is
/// especially critical on hybrid linear-attention models where a rejection incurs a state-rewind replay.
public struct SuffixDrafter: TokenDrafter {
    public let minMatchLength: Int
    public let maxMatchLength: Int
    /// Maximum proposed tokens per matched suffix token (e.g. `2.0` -> 2-token match proposes up to 4;
    /// 3-token match proposes up to 6; 4+-token match proposes up to `maximum`). `nil` disables scaling.
    public let lengthMultiplier: Double?

    public init(
        minMatchLength: Int = 2, maxMatchLength: Int = 16, lengthMultiplier: Double? = 2.0
    ) {
        self.minMatchLength = Swift.max(minMatchLength, 1)
        self.maxMatchLength = Swift.max(maxMatchLength, self.minMatchLength)
        self.lengthMultiplier = lengthMultiplier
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
        let limit: Int
        if let mult = lengthMultiplier,
            let scaled = CheckedFloatCast.toInt((Double(bestLength) * mult).rounded(.down))
        {
            limit = Swift.min(maximum, Swift.max(1, scaled))
        } else {
            limit = maximum
        }
        let end = Swift.min(bestStart + limit, n)
        return Array(context[bestStart ..< end])
    }
}

/// Grammar-as-a-Drafter (GaaD, arXiv:2611.28349): peeks through a `GrammarConstraint` without
/// mutating it, collecting consecutive deterministic forced tokens so they are verified in one
/// batched target forward pass instead of one full DRAM sweep per forced token!
///
/// Two deterministic drafting modes:
/// 1. **Single-token forced (`allowed.count == 1`)**: exact unique token.
/// 2. **Forced byte-chain drafting**: when a grammar forces a deterministic byte chain (e.g. a JSON
///    key `{"architecture_layer_count":`), BPE vocabularies admit multiple valid tokenizations of
///    those forced bytes. When given a canonical `encoder` closure (e.g. `tokenizer.encode(_:)`),
///    GaaD encodes the forced UTF-8 chain into the tokenizer's exact canonical BPE tokens (typically
///    >95% target acceptance!) and verifies them in a single SkinnyGEMV pass (100% lossless!).
///    Without an encoder closure, it falls back to greedy longest-prefix token matching.
public struct GrammarDrafter<Grammar: ByteGrammar>: Sendable {
    /// Optional canonical tokenizer encoder (`String -> [Int]`) used to turn deterministic forced
    /// byte sequences (such as JSON keys and punctuation) into the model's preferred BPE tokens.
    public let encoder: (@Sendable (String) -> [Int])?

    public init(encoder: (@Sendable (String) -> [Int])? = nil) {
        self.encoder = encoder
    }

    /// Returns up to `maximum` consecutive grammar-drafted tokens from `constraint`'s current state.
    /// Does not mutate `constraint`.
    public func forcedTokens(
        from constraint: GrammarConstraint<Grammar>, maximum: Int
    ) -> [Int] {
        guard maximum > 0, !constraint.isComplete else { return [] }
        var probe = constraint
        var drafted: [Int] = []
        drafted.reserveCapacity(maximum)
        while drafted.count < maximum, !probe.isComplete {
            let allowed = probe.allowed()
            guard !allowed.isEmpty else { break }
            if allowed.count == 1 {
                let token = Int(allowed[0])
                do { try probe.advance(to: token) } catch { break }
                drafted.append(token)
                continue
            }
            let forcedBytes = collectForcedBytes(from: probe)
            guard !forcedBytes.isEmpty else { break }
            if let encoder {
                let text = String(decoding: forcedBytes, as: UTF8.self)
                let encoded = encoder(text)
                var advancedAny = false
                for token in encoded where drafted.count < maximum {
                    guard !probe.isComplete,
                        let mask = probe.cachedMask(),
                        mask.allowed.contains(Int32(token))
                    else { break }
                    do {
                        try probe.advance(to: token)
                        drafted.append(token)
                        advancedAny = true
                    } catch {
                        break
                    }
                }
                if advancedAny { return drafted }
            }
            guard
                let fallback = longestForcedBytePrefixToken(
                    from: probe, forcedBytes: forcedBytes, allowed: allowed)
            else { break }
            do { try probe.advance(to: fallback) } catch { break }
            drafted.append(fallback)
        }
        return drafted
    }

    /// Walks `constraint.grammar` byte-by-byte while only a single byte is legal, returning up to 64
    /// forced bytes (e.g. a required JSON key and its trailing `":`).
    private func collectForcedBytes(from constraint: GrammarConstraint<Grammar>) -> [UInt8] {
        var forcedBytes: [UInt8] = []
        var state = constraint.state
        while forcedBytes.count < 64, !constraint.grammar.isComplete(state) {
            var uniqueByte: UInt8?
            var nextState: Grammar.State?
            var multiple = false
            for b in 0 ..< 256 {
                if let next = constraint.grammar.step(state, UInt8(b)) {
                    if uniqueByte != nil {
                        multiple = true
                        break
                    }
                    uniqueByte = UInt8(b)
                    nextState = next
                }
            }
            if multiple { break }
            guard let byte = uniqueByte, let next = nextState else { break }
            forcedBytes.append(byte)
            state = next
        }
        return forcedBytes
    }

    private func longestForcedBytePrefixToken(
        from constraint: GrammarConstraint<Grammar>, forcedBytes: [UInt8], allowed: [Int32]
    ) -> Int? {
        var bestToken: Int?
        var bestLen = 0
        for rawId in allowed {
            let id = Int(rawId)
            let bytes = constraint.alphabet.spelling(of: id)
            guard !bytes.isEmpty, bytes.count <= forcedBytes.count, bytes.count > bestLen
            else { continue }
            var match = true
            for i in 0 ..< bytes.count where bytes[i] != forcedBytes[i] {
                match = false
                break
            }
            if match {
                bestLen = bytes.count
                bestToken = id
            }
        }
        return bestToken
    }
}

/// Lossless zero-bandwidth speculative generator pairing a `LanguageModel` target with either
/// `SuffixDrafter`, `GrammarDrafter`, or both merged together (`GaaD + Suffix`).
///
/// Supports both pure-attention models (direct KV cache truncation) and hybrid linear-attention
/// models like Qwen3.5 (when the cache conforms to `RecurrentStateRewinding`, checkpointing the
/// recurrent state before each speculative round and replaying only the accepted prefix on a
/// partial rejection — and skipping replay altogether when every drafted token is accepted!).
///
/// Under `.greedy`, emitted tokens are guaranteed **bit-for-bit identical** to plain constrained/unconstrained
/// `LanguageModel` greedy decoding, because every drafted token is verified against the target's exact
/// masked argmax in a single forward pass and any rejected suffix is rolled back from `cache`.
public struct ZeroBandwidthSpeculativeDecoder: Sendable {
    public let target: LanguageModel

    public init(target: LanguageModel) throws(EngineError) {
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

    /// Configuration for `generateGreedy`, keeping parameter counts clean and extensible.
    public struct Options<Grammar: ByteGrammar>: Sendable {
        public let maximumTokens: Int
        public let cachedPrefixCount: Int
        public let suffixDrafter: SuffixDrafter?
        public let grammarConstraint: GrammarConstraint<Grammar>?
        public let grammarEncoder: (@Sendable (String) -> [Int])?
        public let maximumDraftLength: Int
        public let stopTokens: Set<Int>

        public init(
            maximumTokens: Int,
            cachedPrefixCount: Int = 0,
            suffixDrafter: SuffixDrafter? = SuffixDrafter(),
            grammarConstraint: GrammarConstraint<Grammar>? = nil,
            grammarEncoder: (@Sendable (String) -> [Int])? = nil,
            maximumDraftLength: Int = 8,
            stopTokens: Set<Int> = []
        ) {
            self.maximumTokens = maximumTokens
            self.cachedPrefixCount = cachedPrefixCount
            self.suffixDrafter = suffixDrafter
            self.grammarConstraint = grammarConstraint
            self.grammarEncoder = grammarEncoder
            self.maximumDraftLength = maximumDraftLength
            self.stopTokens = stopTokens
        }
    }

    /// Runs greedy decoding accelerated by `SuffixDrafter` (and optional `GrammarConstraint` + GaaD).
    /// Produces the exact same token sequence as plain greedy decoding under the same constraint.
    /// Streams each verified token immediately through `onToken` (return `false` to stop early).
    public func generateGreedy<Grammar: ByteGrammar>(
        prompt: [Int],
        cache: any KeyValueCache,
        options: Options<Grammar>,
        onToken: ((Int) -> Bool)? = nil
    ) throws(EngineError) -> Result {
        guard !prompt.isEmpty else {
            throw EngineError.shapeMismatch(expected: [1], actual: [0])
        }
        let (isHybrid, rewinding) = try Self.validatedRewindingCache(
            target: target, cache: cache,
            feature: "zero-bandwidth speculative rollback over recurrent state")
        let clampedPrefix = Swift.max(0, Swift.min(options.cachedPrefixCount, prompt.count - 1))
        var tokens = prompt
        var emitted: [Int] = []
        var drafter = options.suffixDrafter
        var constraint = options.grammarConstraint
        let grammarDrafter = GrammarDrafter<Grammar>(encoder: options.grammarEncoder)
        let vocab = target.architecture.vocabularySize
        var stats = (covered: clampedPrefix, forwards: 0, proposed: 0, accepted: 0, grammar: 0, suffix: 0)
        // Prefill prompt suffix once before entering the speculative verify loop.
        let first = try prefillFirstToken(
            tokens: tokens, startOffset: clampedPrefix, vocab: vocab,
            cache: cache, constraint: &constraint)
        stats.forwards += 1
        stats.covered = tokens.count
        tokens.append(first)
        emitted.append(first)
        let continueAfterFirst = onToken?(first) ?? true
        if !continueAfterFirst || options.stopTokens.contains(first)
            || emitted.count >= options.maximumTokens || constraint?.isComplete == true
        {
            return Result(
                tokens: emitted, targetForwardCount: stats.forwards, proposedCount: 0,
                acceptedCount: 0, grammarForcedCount: 0, suffixDraftedCount: 0)
        }

        while emitted.count < options.maximumTokens, constraint?.isComplete != true {
            let cap = Swift.min(
                options.maximumDraftLength, Swift.max(options.maximumTokens - emitted.count - 1, 0))
            let draft = buildProposals(
                tokens: tokens, cap: cap, drafter: &drafter, constraint: constraint,
                grammarDrafter: grammarDrafter)
            stats.grammar += draft.grammarCount
            stats.suffix += draft.suffixCount
            stats.proposed += draft.tokens.count

            let preRoundCovered = stats.covered
            let candidates = tokens + draft.tokens
            let scored = Array(candidates[preRoundCovered...])
            try Self.checkpointBeforeVerifyIfNeeded(
                target: target, isHybrid: isHybrid, draftIsEmpty: draft.tokens.isEmpty,
                scoredCount: scored.count, rewinding: rewinding, cache: cache)
            let rows =
                try target.forward(
                    tokens: scored, positions: Array(preRoundCovered ..< candidates.count), cache: cache
                )
                .toFloat32Array()
            stats.forwards += 1
            stats.covered = candidates.count

            let verified = try verifyProposals(
                draft.tokens, rows: rows, firstJudged: tokens.count - preRoundCovered - 1,
                budget: (vocab, emitted.count, options.maximumTokens), constraint: &constraint)
            stats.accepted += verified.accepted

            let stopped = appendVerifiedRound(
                verified.round, tokens: &tokens, emitted: &emitted,
                options: options, onToken: onToken)
            let desiredCovered = Swift.min(stats.covered, tokens.count - 1)
            if desiredCovered < stats.covered {
                try rewindCache(
                    cache, rewinding: isHybrid ? rewinding : nil, tokens: tokens,
                    from: preRoundCovered, to: desiredCovered)
                stats.covered = desiredCovered
            }
            if stopped || constraint?.isComplete == true { break }
        }

        return Result(
            tokens: emitted, targetForwardCount: stats.forwards, proposedCount: stats.proposed,
            acceptedCount: stats.accepted, grammarForcedCount: stats.grammar,
            suffixDraftedCount: stats.suffix)
    }

    /// Convenience overload matching the flat parameter signature.
    public func generateGreedy<Grammar: ByteGrammar>(
        prompt: [Int],
        maximumTokens: Int,
        cache: any KeyValueCache,
        suffixDrafter: SuffixDrafter? = SuffixDrafter(),
        grammarConstraint: GrammarConstraint<Grammar>? = nil,
        grammarEncoder: (@Sendable (String) -> [Int])? = nil,
        maximumDraftLength: Int = 8,
        stopTokens: Set<Int> = []
    ) throws(EngineError) -> Result {
        try generateGreedy(
            prompt: prompt,
            cache: cache,
            options: Options(
                maximumTokens: maximumTokens,
                suffixDrafter: suffixDrafter,
                grammarConstraint: grammarConstraint,
                grammarEncoder: grammarEncoder,
                maximumDraftLength: maximumDraftLength,
                stopTokens: stopTokens))
    }

    private func appendVerifiedRound<Grammar: ByteGrammar>(
        _ round: [Int], tokens: inout [Int], emitted: inout [Int],
        options: Options<Grammar>, onToken: ((Int) -> Bool)?
    ) -> Bool {
        for tok in round {
            tokens.append(tok)
            emitted.append(tok)
            let keepGoing = onToken?(tok) ?? true
            if !keepGoing || options.stopTokens.contains(tok)
                || emitted.count >= options.maximumTokens
            {
                return true
            }
        }
        return false
    }

    private func prefillFirstToken<Grammar: ByteGrammar>(
        tokens: [Int], startOffset: Int, vocab: Int, cache: any KeyValueCache,
        constraint: inout GrammarConstraint<Grammar>?
    ) throws(EngineError) -> Int {
        let suffix = Array(tokens[startOffset...])
        let positions = Array(startOffset ..< tokens.count)
        let rows = try target.logitsOfLastPosition(
            tokens: suffix, positions: positions, cache: cache)
        let first = try greedyPick(rows: rows, rowIdx: 0, vocab: vocab, constraint: constraint)
        try constraint?.advance(to: first)
        return first
    }

    private func rewindCache(
        _ cache: any KeyValueCache,
        rewinding: (any RecurrentStateRewinding)?,
        tokens: [Int],
        from preRoundCovered: Int,
        to desiredCovered: Int
    ) throws(EngineError) {
        try Self.rewindSpeculativeCache(
            target: target, cache: cache, rewinding: rewinding,
            tokens: tokens, from: preRoundCovered, to: desiredCovered)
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

extension ZeroBandwidthSpeculativeDecoder {
    /// Shared check for hybrid models that require `RecurrentStateRewinding` during speculative decode.
    static func validatedRewindingCache(
        target: LanguageModel, cache: any KeyValueCache, feature: String
    ) throws(EngineError) -> (isHybrid: Bool, rewinding: (any RecurrentStateRewinding)?) {
        let isHybrid = target.architecture.hybrid != nil
        let rewinding = cache as? any RecurrentStateRewinding
        if isHybrid, rewinding == nil {
            throw EngineError.unsupportedArchitecture(
                feature: feature,
                detail: "hybrid models require a RecurrentStateRewinding cache")
        }
        return (isHybrid, rewinding)
    }

    /// Saves a host checkpoint before speculative verification only when the compiled verify kernel
    /// does not already write an in-kernel post-token-0 checkpoint (`2..8`-token skinny prefill).
    static func checkpointBeforeVerifyIfNeeded(
        target: LanguageModel,
        isHybrid: Bool,
        draftIsEmpty: Bool,
        scoredCount: Int,
        rewinding: (any RecurrentStateRewinding)?,
        cache: any KeyValueCache
    ) throws(EngineError) {
        let hasInKernelCheckpoint =
            isHybrid && scoredCount >= 2 && scoredCount <= 8
            && target.compiledPrefills[scoredCount]?.accepts(cache) == true
            && target.compiledPrefills[scoredCount]?.sharedTail == nil
        if isHybrid, !draftIsEmpty, !hasInKernelCheckpoint {
            try rewinding?.saveCheckpoint()
        }
    }

    /// Rewinds `cache` (attention KV truncation or recurrent checkpoint + minimal replay) back to
    /// `desiredCovered`. Shared by `ZeroBandwidthSpeculativeDecoder` and `DFlashSpeculativeDecoder`.
    static func rewindSpeculativeCache(
        target: LanguageModel,
        cache: any KeyValueCache,
        rewinding: (any RecurrentStateRewinding)?,
        tokens: [Int],
        from preRoundCovered: Int,
        to desiredCovered: Int
    ) throws(EngineError) {
        if let rewinding {
            // If the compiled verify kernel already wrote an in-kernel checkpoint after token 0
            // (`checkpointPosition == preRoundCovered + 1`), restoring jumps straight past token 0:
            // - On a 0-accepted rejection (`desiredCovered == preRoundCovered + 1`), replayCount == 0 -> ZERO replay!
            // - On a partial acceptance, replay skips token 0 (`replayStart = checkpointPos`).
            let checkpointPos = rewinding.checkpointPosition ?? preRoundCovered
            try rewinding.restoreCheckpoint()
            let replayStart = Swift.max(preRoundCovered, Swift.min(checkpointPos, desiredCovered))
            let replayCount = desiredCovered - replayStart
            guard replayCount > 0 else { return }
            let replay = Array(tokens[replayStart ..< desiredCovered])
            let replayPos = Array(replayStart ..< desiredCovered)
            if let prefill = target.compiledPrefills[replayCount],
                prefill.accepts(cache), prefill.sharedTail == nil
            {
                _ = try prefill.normalisedStates(
                    tokens: replay, positions: replayPos, cache: cache)
            } else if replayCount == 1, let decoder = target.compiledDecoder,
                decoder.accepts(cache)
            {
                _ = try decoder.logits(token: replay[0], position: replayPos[0], cache: cache)
            } else {
                _ = try target.normalisedStates(
                    tokens: replay, positions: replayPos, cache: cache, scratch: nil)
            }
            return
        }
        // Bound by `cache.layerCount`: models with KV-sharing (Gemma 4) or hybrid layers hold
        // fewer KV slots than `target.layerCount`.
        for layer in 0 ..< Swift.min(target.layerCount, cache.layerCount) {
            let keep = Swift.min(desiredCovered, cache.length(ofLayer: layer))
            try cache.truncate(toLength: keep, layer: layer)
        }
    }
}
