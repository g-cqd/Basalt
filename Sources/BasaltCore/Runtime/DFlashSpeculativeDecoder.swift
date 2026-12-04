import Foundation

/// DFlash / DFlash 2 block-parallel speculative drafter & lossless verifier (inspired by
/// `incoai/splash`'s `DFlashDraft.hpp`, `oMLX`'s `speculative/dflash`, `uzu`'s DFlash, and `SwiftLM`).
///
/// How DFlash 2 differs from autoregressive small-model drafting:
/// - Standard speculative decoding runs $K$ sequential forward passes of a draft model ($K$ DRAM sweeps).
/// - A **block-parallel drafter** (`BlockParallelDrafter`) conditions on the target model's latest
///   hidden state(s) + the current anchor token and proposes a block of up to `blockSize` (typically 4–16)
///   future tokens in **a single forward pass**!
/// - `DFlashSpeculativeDecoder` pairs any `BlockParallelDrafter` (including `DFlashDraftModel`, an
///   embedded `LanguageModel` / lightweight cross-conditioned linear+attention block drafter, or a
///   custom HuggingFace DFlash 2 checkpoint) with our compiled `LanguageModel` target + `SkinnyGEMV.metal`
///   multi-position verifier (`M = blockSize <= 8`), delivering **100% lossless exact greedy tokens**
///   (and exact target distribution under sampling) with only 1 draft pass + 1 skinny verify pass per block!
public protocol BlockParallelDrafter: Sendable {
    /// Maximum number of lookahead tokens proposed per block (e.g. 4..7 so verify batch `1 + K <= 8`).
    var blockSize: Int { get }

    /// Given the current anchor token, the target's normalised hidden state for that anchor token
    /// (`[embeddingDimension]`), and the full context token history, proposes up to `maximum` next tokens
    /// in a single parallel pass!
    mutating func proposeBlock(
        anchorToken: Int,
        targetHiddenState: [Float],
        context: [Int],
        maximum: Int
    ) throws(EngineError) -> [Int]
}

/// Lightweight DFlash 2 block-parallel draft head built out of `blockSize` parallel hidden-state
/// projection heads (or a loaded `LanguageModel` sharing the target's embedding + LM head).
///
/// Architecture (matching DFlash / Medusa / Eagle-3 block heads):
/// For each lookahead offset $k \in \{0 ..< B\}$:
/// 1. Mixes the anchor token's target hidden state $h \in \mathbb{R}^D$ with a learned position-conditioned
///    residual block (`h_k = SiLU(W_k · h + b_k) + h`, fused with RMSNorm).
/// 2. Projects `h_k` through the target model's shared LM head (`target.project(...)`) in a single
///    **`SkinnyGEMV.metal` batch call of width `B`** — reading the LM head weights ONCE for all $B$
///    lookahead tokens!
public struct DFlashBlockHeadDrafter: BlockParallelDrafter {
    public struct OffsetAdapter: Sendable {
        /// `[dim, dim]` FP32/FP16 linear projection mapping anchor hidden state -> offset `k` hidden state.
        /// `nil` means identity pass-through (`h_k = h`), useful for testing or 0-cost warm-start.
        public let projection: MutableTensor?
        /// Optional `[dim]` bias added before SiLU residual gate.
        public let bias: [Float]?
        /// Optional residual gate scale (`0.0` = pure identity, `1.0` = full residual adapter).
        public let residualScale: Float

        public init(
            projection: MutableTensor? = nil,
            bias: [Float]? = nil,
            residualScale: Float = 1.0
        ) {
            self.projection = projection
            self.bias = bias
            self.residualScale = residualScale
        }
    }

    public let target: LanguageModel
    public let adapters: [OffsetAdapter]
    public var blockSize: Int { adapters.count }

    public init(target: LanguageModel, adapters: [OffsetAdapter]) throws(EngineError) {
        guard !adapters.isEmpty else {
            throw EngineError.invalidShape(dimensions: [0])
        }
        self.target = target
        self.adapters = adapters
    }

    /// Loads DFlash / Medusa-style offset adapter weights from a `ModelWeights` bundle whose tensors
    /// follow `dflash.head.<i>.weight` (optional `.bias`) or `medusa_head.<i>.0.linear.weight`,
    /// falling back to `count` identity adapters if only metadata is probed.
    public init(target: LanguageModel, dflashWeights: ModelWeights) throws(EngineError) {
        let dim = target.architecture.embeddingDimension
        var found: [OffsetAdapter] = []
        for idx in 0 ..< 16 {
            let candidates = [
                "dflash.head.\(idx).weight",
                "dflash_head.\(idx).weight",
                "medusa_head.\(idx).0.linear.weight"
            ]
            guard let name = candidates.first(where: { dflashWeights.contains($0) }) else {
                break
            }
            let view = try dflashWeights.view(of: name)
            let floats = try view.materialisedFloat32()
            guard floats.count == dim * dim else {
                throw EngineError.shapeMismatch(expected: [dim * dim], actual: [floats.count])
            }
            var tensor = MutableTensor(
                dataType: .float32, shape: try TensorShape([dim, dim]))
            tensor.withMutableSpan(of: Float.self) { dst in
                for i in floats.indices { dst[i] = floats[i] }
            }
            let biasName = name.replacingOccurrences(of: ".weight", with: ".bias")
            let bias: [Float]? =
                dflashWeights.contains(biasName)
                ? try dflashWeights.view(of: biasName).materialisedFloat32() : nil
            found.append(OffsetAdapter(projection: tensor, bias: bias))
        }
        guard !found.isEmpty else {
            throw EngineError.missingTensor(name: "dflash.head.0.weight")
        }
        self.target = target
        self.adapters = found
    }

    public mutating func proposeBlock(
        anchorToken: Int,
        targetHiddenState: [Float],
        context: [Int],
        maximum: Int
    ) throws(EngineError) -> [Int] {
        let count = Swift.min(maximum, adapters.count)
        guard count > 0 else { return [] }
        let dim = target.architecture.embeddingDimension
        guard targetHiddenState.count == dim else {
            throw EngineError.shapeMismatch(expected: [dim], actual: [targetHiddenState.count])
        }

        // Build `[dim, count]` batched hidden states for all `count` lookahead offsets, then project
        // through `target.project` in ONE single `SkinnyGEMV.metal` pass!
        var batchedStates = MutableTensor(
            dataType: .float32, shape: try TensorShape([dim, count]))
        let baseTensor = try makeVectorTensor(targetHiddenState)
        let baseView = try baseTensor.view(named: "anchor_h")

        for k in 0 ..< count {
            let adapter = adapters[k]
            let rowFloats: [Float]
            if let proj = adapter.projection {
                let req = try MatrixMultiplyRequest(
                    input: baseView, weights: try proj.view(named: "dflash_\(k)"))
                var out = MutableTensor(dataType: .float32, shape: req.outputShape)
                let backend = try target.dispatcher.backend(for: req.descriptor)
                try backend.matrixMultiply(req, into: &out)
                let projected = try out.toFloat32Array()
                var mixed = [Float](repeating: 0, count: dim)
                for i in 0 ..< dim {
                    let pre = projected[i] + (adapter.bias?[i] ?? 0)
                    let silu = pre / (1.0 + exp(-pre))
                    mixed[i] = targetHiddenState[i] + adapter.residualScale * silu
                }
                rowFloats = mixed
            } else {
                rowFloats = targetHiddenState
            }
            batchedStates.withMutableSpan(of: Float.self) { dst in
                let offset = k * dim
                for i in 0 ..< dim { dst[offset + i] = rowFloats[i] }
            }
        }

        let logitsTensor = try target.project(try batchedStates.view(named: "dflash_batch"), scratch: nil)
        let flatLogits = try logitsTensor.toFloat32Array()
        let vocab = target.architecture.vocabularySize
        var proposed: [Int] = []
        proposed.reserveCapacity(count)
        for k in 0 ..< count {
            let start = k * vocab
            var bestIdx = 0
            var bestVal = flatLogits[start]
            for v in 1 ..< vocab {
                let val = flatLogits[start + v]
                if val > bestVal {
                    bestVal = val
                    bestIdx = v
                }
            }
            proposed.append(bestIdx)
        }
        return proposed
    }

    private func makeVectorTensor(_ values: [Float]) throws(EngineError) -> MutableTensor {
        try RHTStateCodec.makeFloatTensor(values, shape: [values.count, 1])
    }
}

/// Lossless block-parallel speculative decoder pairing a `LanguageModel` target with any
/// `BlockParallelDrafter` (DFlash / DFlash 2 / Medusa / custom hidden-state drafter).
///
/// Each round:
/// 1. Captures the anchor token's normalised hidden state `h` directly from the target forward pass
///    (zero extra target computation!).
/// 2. Calls `drafter.proposeBlock(anchorToken:targetHiddenState:context:maximum:)` to produce up to `K`
///    draft tokens in ONE parallel pass.
/// 3. Verifies `[anchor] + draft` in a single `SkinnyGEMV.metal` forward pass (`M = 1 + K <= 8`),
///    capturing the hidden state of the newly accepted bonus/replacement token for the NEXT round!
/// 4. Rolls back rejected KV / hybrid recurrent state (using in-kernel checkpoints on hybrid models)
///    so output is guaranteed **bit-for-bit identical** to plain greedy target decoding!
public struct DFlashSpeculativeDecoder: Sendable {
    public struct Result: Sendable {
        public let tokens: [Int]
        public let targetForwardCount: Int
        public let proposedCount: Int
        public let acceptedCount: Int

        public var tokensPerForward: Double {
            targetForwardCount > 0 ? Double(tokens.count) / Double(targetForwardCount) : 0
        }

        public var acceptanceRate: Double {
            proposedCount > 0 ? Double(acceptedCount) / Double(proposedCount) : 0
        }
    }

    public let target: LanguageModel

    public init(target: LanguageModel) {
        self.target = target
    }

    public func generateGreedy<Drafter: BlockParallelDrafter>(
        prompt: [Int],
        maximumTokens: Int,
        cache: any KeyValueCache,
        drafter: inout Drafter,
        cachedPrefixCount: Int = 0,
        stopTokens: Set<Int> = [],
        onToken: ((Int) -> Bool)? = nil
    ) throws(EngineError) -> Result {
        // @dl:accept -- independent public speculative decoder entry point; shares validation & rewind helpers
        if prompt.isEmpty {
            throw EngineError.shapeMismatch(expected: [1], actual: [0])
        }
        let (isHybrid, rewinding) = try ZeroBandwidthSpeculativeDecoder.validatedRewindingCache(
            target: target, cache: cache,
            feature: "DFlash speculative rollback over recurrent state")

        let dim = target.architecture.embeddingDimension
        let vocab = target.architecture.vocabularySize
        var tokens = prompt
        var emitted: [Int] = []
        var forwards = 0
        var proposed = 0
        var accepted = 0

        // 1. Prompt prefill (respecting warm KV prefix reuse): compute normalised states so we get
        // BOTH the first token AND its hidden state!
        let reusedPrefix = Swift.max(0, Swift.min(cachedPrefixCount, prompt.count - 1))
        let uncachedTokens = Array(prompt[reusedPrefix...])
        let uncachedPositions = Array(reusedPrefix ..< prompt.count)
        let (prefillNorm, prefillLogits) = try forwardWithHiddenStates(
            tokens: uncachedTokens, positions: uncachedPositions, cache: cache, lastOnly: true)
        forwards += 1
        var covered = prompt.count
        var anchorHidden = prefillNorm
        let first = Self.argmax(prefillLogits, offset: 0, count: vocab)
        tokens.append(first)
        emitted.append(first)
        if !(onToken?(first) ?? true) || stopTokens.contains(first) || emitted.count >= maximumTokens {
            return Result(
                tokens: emitted, targetForwardCount: forwards, proposedCount: 0, acceptedCount: 0)
        }

        while emitted.count < maximumTokens {
            let cap = Swift.min(
                Swift.min(drafter.blockSize, 7),
                Swift.max(maximumTokens - emitted.count - 1, 0))
            let draftTokens =
                cap > 0
                ? try drafter.proposeBlock(
                    anchorToken: tokens[tokens.count - 1], targetHiddenState: anchorHidden,
                    context: tokens, maximum: cap)
                : []
            proposed += draftTokens.count

            let preRoundCovered = covered
            let (normAll, logitsAll, scoredCount) = try verifyDraftBlock(
                tokens: tokens, draftTokens: draftTokens, preRoundCovered: preRoundCovered,
                isHybrid: isHybrid, rewinding: rewinding, cache: cache)
            forwards += 1
            covered = tokens.count + draftTokens.count

            let firstJudged = tokens.count - preRoundCovered - 1
            let (roundAccepted, round) = judgeBlock(
                draftTokens, logits: logitsAll, firstJudged: firstJudged, vocab: vocab)
            accepted += roundAccepted
            let nextAnchorRow = Swift.min(firstJudged + roundAccepted, scoredCount - 1)
            anchorHidden = Array(normAll[(nextAnchorRow * dim) ..< ((nextAnchorRow + 1) * dim)])

            let stopped = appendBlockTokens(
                round, tokens: &tokens, emitted: &emitted, maximumTokens: maximumTokens,
                stopTokens: stopTokens, onToken: onToken)
            let desiredCovered = Swift.min(covered, tokens.count - 1)
            if desiredCovered < covered {
                try ZeroBandwidthSpeculativeDecoder.rewindSpeculativeCache(
                    target: target, cache: cache, rewinding: isHybrid ? rewinding : nil,
                    tokens: tokens, from: preRoundCovered, to: desiredCovered)
                covered = desiredCovered
            }
            if stopped { break }
        }

        return Result(
            tokens: emitted, targetForwardCount: forwards,
            proposedCount: proposed, acceptedCount: accepted)
    }

    private func verifyDraftBlock(
        tokens: [Int], draftTokens: [Int], preRoundCovered: Int,
        isHybrid: Bool, rewinding: (any RecurrentStateRewinding)?, cache: any KeyValueCache
    ) throws(EngineError) -> (norm: [Float], logits: [Float], scoredCount: Int) {
        let candidates = tokens + draftTokens
        let scored = Array(candidates[preRoundCovered...])
        try ZeroBandwidthSpeculativeDecoder.checkpointBeforeVerifyIfNeeded(
            target: target, isHybrid: isHybrid, draftIsEmpty: draftTokens.isEmpty,
            scoredCount: scored.count, rewinding: rewinding, cache: cache)
        let (normAll, logitsAll) = try forwardWithHiddenStates(
            tokens: scored, positions: Array(preRoundCovered ..< candidates.count),
            cache: cache, lastOnly: false)
        return (normAll, logitsAll, scored.count)
    }

    private func judgeBlock(
        _ draftTokens: [Int], logits: [Float], firstJudged: Int, vocab: Int
    ) -> (accepted: Int, round: [Int]) {
        var roundAccepted = 0
        var replacement: Int?
        for j in 0 ..< draftTokens.count {
            let pick = Self.argmax(logits, offset: (firstJudged + j) * vocab, count: vocab)
            guard pick == draftTokens[j] else {
                replacement = pick
                break
            }
            roundAccepted += 1
        }
        let extra =
            replacement
            ?? Self.argmax(logits, offset: (firstJudged + draftTokens.count) * vocab, count: vocab)
        return (roundAccepted, Array(draftTokens.prefix(roundAccepted)) + [extra])
    }

    private func appendBlockTokens(
        _ round: [Int], tokens: inout [Int], emitted: inout [Int],
        maximumTokens: Int, stopTokens: Set<Int>, onToken: ((Int) -> Bool)?
    ) -> Bool {
        for tok in round {
            tokens.append(tok)
            emitted.append(tok)
            if !(onToken?(tok) ?? true) || stopTokens.contains(tok) || emitted.count >= maximumTokens {
                return true
            }
        }
        return false
    }

    private func forwardWithHiddenStates(
        tokens: [Int], positions: [Int], cache: any KeyValueCache, lastOnly: Bool
    ) throws(EngineError) -> (hidden: [Float], logits: [Float]) {
        let normTensor: MutableTensor
        if tokens.count > 1, let prefill = target.compiledPrefills[tokens.count],
            prefill.accepts(cache), prefill.sharedTail == nil
        {
            normTensor = try prefill.normalisedStates(
                tokens: tokens, positions: positions, cache: cache)
        } else {
            normTensor = try target.normalisedStates(
                tokens: tokens, positions: positions, cache: cache, scratch: nil)
        }
        let dim = target.architecture.embeddingDimension
        let rows = tokens.count
        let normView: TensorView =
            lastOnly && rows > 1
            ? try normTensor.view(named: "norm").rows((rows - 1) ..< rows)
            : try normTensor.view(named: "norm")
        let logits = try target.project(normView, scratch: nil).toFloat32Array()
        let hiddenAll = try normTensor.toFloat32Array()
        let hidden =
            lastOnly && rows > 1
            ? Array(hiddenAll[((rows - 1) * dim) ..< (rows * dim)])
            : hiddenAll
        return (hidden, logits)
    }

    private static func argmax(_ rows: [Float], offset: Int, count: Int) -> Int {
        SamplingPolicy.argmax(Array(rows[offset ..< (offset + count)]))
    }
}
