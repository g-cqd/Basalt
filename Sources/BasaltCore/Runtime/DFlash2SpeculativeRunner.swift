import Foundation

/// Telemetry returned by ``DFlash2SpeculativeRunner``.
public struct DFlash2GenerationResult: Sendable {
    public let tokens: [Int]
    public let draftRounds: Int
    public let proposedTokens: Int
    public let acceptedDraftTokens: Int
    /// Average tokens emitted per target verification pass (`(acceptedDraft + rounds) / rounds`).
    public var meanAcceptanceLength: Double {
        guard draftRounds > 0 else { return 1.0 }
        return Double(acceptedDraftTokens + draftRounds) / Double(draftRounds)
    }
}

/// Lossless DFlash / DFlash2 speculative decoding driver pairing a target ``LanguageModel`` (e.g.
/// `Nanbeige4.3-3B` with `num_loops = 2`) with a ``DFlash2Model`` parallel drafter.
public enum DFlash2SpeculativeRunner {
    private struct VerifyContext {
        let target: LanguageModel
        let dflash: DFlash2Model
        let targetCache: any DecoderCache
        let policy: SamplingPolicy
        let isGreedy: Bool
    }

    /// Generates up to `options.maximumTokens` lossless tokens, streaming each accepted token to `onToken`.
    /// When `cachedPrefixCount > 0`, reuses `[0 ..< cachedPrefixCount]` already resident in BOTH
    /// `targetCache` and `draftCache` (multi-turn prefix reuse!).
    public static func generate(
        prompt: [Int],
        options: GenerationOptions,
        target: LanguageModel,
        dflash: DFlash2Model,
        targetCache: any DecoderCache,
        draftCache: any KeyValueCache,
        cachedPrefixCount: Int = 0,
        onToken: (Int) -> Bool = { _ in true }
    ) throws(EngineError) -> DFlash2GenerationResult {
        guard !prompt.isEmpty, options.maximumTokens > 0 else {
            return DFlash2GenerationResult(
                tokens: [], draftRounds: 0, proposedTokens: 0, acceptedDraftTokens: 0)
        }
        var targetRng = SeededGenerator(seed: options.seed)
        var draftRng = SeededGenerator(seed: options.seed ^ 0x85EB_CA6B_9E37_79B9)
        let prefix = Swift.min(
            Swift.max(cachedPrefixCount, 0),
            Swift.min(prompt.count - 1, draftCache.length(ofLayer: 0)))
        if draftCache.length(ofLayer: 0) > prefix {
            try draftCache.truncate(toLength: prefix)
        }

        let lastLogits = try prefillPrompt(
            prompt, startingAt: prefix, target: target, dflash: dflash,
            targetCache: targetCache, draftCache: draftCache)

        var emitted: [Int] = []
        emitted.reserveCapacity(options.maximumTokens)
        var current = sampleTarget(logits: lastLogits, policy: options.policy, rng: &targetRng)
        emitted.append(current)
        if !onToken(current) || options.stopTokens.contains(current)
            || emitted.count >= options.maximumTokens
        {
            return DFlash2GenerationResult(
                tokens: emitted, draftRounds: 0, proposedTokens: 0, acceptedDraftTokens: 0)
        }

        let sampling = draftSampling(for: options.policy)
        let isGreedy = Self.isGreedyPolicy(options.policy)
        let verifyCtx = VerifyContext(
            target: target, dflash: dflash, targetCache: targetCache,
            policy: options.policy, isGreedy: isGreedy)
        var pos = prompt.count
        var rounds = 0
        var proposedTotal = 0
        var acceptedTotal = 0

        while emitted.count < options.maximumTokens {
            let maxDraft = Swift.min(dflash.metadata.blockSize - 1, options.maximumTokens - emitted.count)
            let proposal = try dflash.draftBlock(
                anchorToken: current, startPosition: pos, maximumDraft: maxDraft,
                cache: draftCache, sampling: sampling, generator: &draftRng)

            let verifyTokens = [current] + proposal.tokens
            let verifyPositions = (0 ..< verifyTokens.count).map { pos + $0 }
            let (accepted, nextToken, verifyTaps) = try runVerifyStep(
                tokens: verifyTokens, positions: verifyPositions,
                proposal: proposal, ctx: verifyCtx, rng: &targetRng)
            rounds += 1
            proposedTotal += proposal.tokens.count
            acceptedTotal += accepted

            let committed = accepted + 1
            let nextPos = pos + committed
            if committed < verifyTokens.count { try targetCache.truncate(toPosition: nextPos) }
            let acceptedTaps = try sliceLeadingRows(
                verifyTaps, count: committed, dim: target.architecture.embeddingDimension)
            try dflash.inject(
                layerInputs: acceptedTaps, positions: Array(verifyPositions.prefix(committed)),
                into: draftCache)

            if emitAccepted(
                proposal: proposal, accepted: accepted, nextToken: nextToken,
                options: options, emitted: &emitted, onToken: onToken)
            {
                break
            }
            pos = nextPos
            current = nextToken
        }

        return DFlash2GenerationResult(
            tokens: emitted, draftRounds: rounds,
            proposedTokens: proposedTotal, acceptedDraftTokens: acceptedTotal)
    }

    private static func runVerifyStep(
        tokens verifyTokens: [Int],
        positions verifyPositions: [Int],
        proposal: DFlash2Proposal,
        ctx: VerifyContext,
        rng: inout SeededGenerator
    ) throws(EngineError) -> (accepted: Int, nextToken: Int, taps: [Int: MutableTensor]) {
        let taps = ctx.dflash.metadata.targetLayers
        if ctx.isGreedy, let accel = ctx.dflash.accelerator {
            let (normalised, verifyTaps) = try ctx.target.normalisedStatesWithLayerInputs(
                tokens: verifyTokens, positions: verifyPositions,
                cache: ctx.targetCache, captureLayerInputs: taps)
            if let picks = try accel.greedyTargetArgmax(normalised: normalised, rows: verifyTokens.count) {
                let k = proposal.tokens.count
                for i in 0 ..< k where picks[i] != proposal.tokens[i] {
                    return (i, picks[i], verifyTaps)
                }
                return (k, picks[k], verifyTaps)
            }
        }
        let (verifyLogitsTensor, verifyTaps) = try ctx.target.forwardWithLayerInputs(
            tokens: verifyTokens, positions: verifyPositions,
            cache: ctx.targetCache, captureLayerInputs: taps)
        let flatLogits = try verifyLogitsTensor.toFloat32Array()
        let (accepted, nextToken) = verifyProposal(
            proposal: proposal, flatLogits: flatLogits,
            vocab: ctx.target.architecture.vocabularySize, policy: ctx.policy, rng: &rng)
        return (accepted, nextToken, verifyTaps)
    }

    private static func prefillPrompt(
        _ prompt: [Int],
        startingAt prefix: Int,
        target: LanguageModel,
        dflash: DFlash2Model,
        targetCache: any DecoderCache,
        draftCache: any KeyValueCache
    ) throws(EngineError) -> [Float] {
        let vocab = target.architecture.vocabularySize
        let taps = dflash.metadata.targetLayers
        let tapSet = Set(taps)
        let compiledWidths = target.compiledPrefills
            .filter { tapSet.isSubset(of: Set($0.value.capturedLayers)) }
            .map(\.key)
            .sorted(by: >)
        var lastLogits = [Float](repeating: 0, count: vocab)
        var start = prefix
        while start < prompt.count {
            let remaining = prompt.count - start
            let step = compiledWidths.first(where: { $0 <= remaining }) ?? Swift.min(remaining, 256)
            let end = start + step
            let chunk = Array(prompt[start ..< end])
            let positions = Array(start ..< end)
            let (normalised, captured) = try target.normalisedStatesWithLayerInputs(
                tokens: chunk, positions: positions, cache: targetCache, captureLayerInputs: taps)
            try dflash.inject(layerInputs: captured, positions: positions, into: draftCache)
            if end == prompt.count {
                // Project ONLY the final prompt row (saves up to 256x LM-head FLOPs & memory!).
                lastLogits = try target.projectLastRowAfterForward(normalised, cache: targetCache)
            }
            start = end
        }
        return lastLogits
    }

    private static func isGreedyPolicy(_ policy: SamplingPolicy) -> Bool {
        switch policy {
            case .greedy: true
            case .temperature(let t): t <= 0
            case .configured(let cfg): cfg.temperature <= 0 || cfg.topK == 1
        }
    }

    private static func draftSampling(for policy: SamplingPolicy) -> DFlash2DraftSampling {
        switch policy {
            case .greedy: DFlash2DraftSampling(temperature: 0, pMin: 0, probabilistic: false)
            case .temperature(let t):
                DFlash2DraftSampling(temperature: t, pMin: 0, probabilistic: t > 0)
            case .configured(let cfg):
                DFlash2DraftSampling(
                    temperature: cfg.temperature, pMin: 0, probabilistic: cfg.temperature > 0)
        }
    }

    private static func emitAccepted(
        proposal: DFlash2Proposal,
        accepted: Int,
        nextToken: Int,
        options: GenerationOptions,
        emitted: inout [Int],
        onToken: (Int) -> Bool
    ) -> Bool {
        for i in 0 ..< accepted {
            let tok = proposal.tokens[i]
            emitted.append(tok)
            if !onToken(tok) || options.stopTokens.contains(tok)
                || emitted.count >= options.maximumTokens
            {
                return true
            }
        }
        emitted.append(nextToken)
        return !onToken(nextToken) || options.stopTokens.contains(nextToken)
            || emitted.count >= options.maximumTokens
    }

    private static func verifyProposal(
        proposal: DFlash2Proposal,
        flatLogits: [Float],
        vocab: Int,
        policy: SamplingPolicy,
        rng: inout SeededGenerator
    ) -> (accepted: Int, nextToken: Int) {
        let k = proposal.tokens.count
        if isGreedyPolicy(policy) {
            for i in 0 ..< k {
                let targetPick = argmaxSlice(flatLogits, offset: i * vocab, count: vocab)
                if targetPick != proposal.tokens[i] { return (i, targetPick) }
            }
            return (k, argmaxSlice(flatLogits, offset: k * vocab, count: vocab))
        }
        for i in 0 ..< k {
            let row = Array(flatLogits[i * vocab ..< (i + 1) * vocab])
            let p = policy.distribution(from: row)
            let draftTok = proposal.tokens[i]
            let qDist = i < proposal.distributions.count ? proposal.distributions[i] : []
            let qProb = qDist.first(where: { $0.token == draftTok })?.probability ?? 0
            let pProb = draftTok < p.count ? p[draftTok] : 0
            let acceptProb: Float = qProb > 0 ? Swift.min(1.0, pProb / qProb) : 0
            if Float(rng.uniform()) < acceptProb { continue }
            var residual = p
            for (tok, qp) in qDist where tok < residual.count {
                residual[tok] = Swift.max(0, residual[tok] - qp)
            }
            let sum = residual.reduce(0, +)
            let corrected: Int
            if sum > 1e-8 {
                let inv = 1.0 / sum
                for j in residual.indices { residual[j] *= inv }
                corrected = SamplingPolicy.draw(from: residual, using: &rng)
            } else {
                corrected = SamplingPolicy.draw(from: p, using: &rng)
            }
            return (i, corrected)
        }
        let bonusRow = Array(flatLogits[k * vocab ..< (k + 1) * vocab])
        return (k, sampleTarget(logits: bonusRow, policy: policy, rng: &rng))
    }

    private static func sampleTarget(
        logits: [Float], policy: SamplingPolicy, rng: inout SeededGenerator
    ) -> Int {
        if isGreedyPolicy(policy) { return SamplingPolicy.argmax(logits) }
        return SamplingPolicy.draw(from: policy.distribution(from: logits), using: &rng)
    }

    private static func argmaxSlice(_ flat: [Float], offset: Int, count: Int) -> Int {
        var bestIdx = 0
        var bestVal = flat[offset]
        for i in 1 ..< count where flat[offset + i] > bestVal {
            bestVal = flat[offset + i]
            bestIdx = i
        }
        return bestIdx
    }

    private static func sliceLeadingRows(
        _ taps: [Int: MutableTensor], count: Int, dim: Int
    ) throws(EngineError) -> [Int: MutableTensor] {
        var out: [Int: MutableTensor] = [:]
        out.reserveCapacity(taps.count)
        let shape = try TensorShape([dim, count])
        let total = dim * count
        for (layer, tensor) in taps {
            let src = try tensor.toFloat32Array()
            var sliced = MutableTensor(dataType: .float32, shape: shape)
            sliced.withMutableSpan(of: Float.self) { dst in
                for i in 0 ..< total { dst[i] = src[i] }
            }
            out[layer] = sliced
        }
        return out
    }
}
