import func Foundation.sqrtf

/// A Qwen3.5 checkpoint's multi-token-prediction head, read as a draft model: from the trunk's normalised hidden state at
/// position `p` and the token at `p + 1`, it proposes the token at `p + 2`.
///
/// The convention was established by acceptance, not read off a document (`MetalHybridDraftHeadTests`): the embedding
/// half first, the trunk's state after its final normalisation, 68% of proposals accepted on the 0.8B; the halves swapped
/// accept at chance. The block is the trunk's own kind of gated attention block, run by `TransformerLayer`.
public struct HybridDraftHead: Sendable {
    let block: TransformerLayer
    let projection: TensorView
    let embeddingNorm: TensorView
    let hiddenNorm: TensorView
    let outputNorm: TensorView

    /// The block's key/value slot, past every slot of the trunk.
    public let cacheSlot: Int

    /// The block's index among the checkpoint's blocks: the first past the trunk.
    let blockIndex: Int

    /// Lightweight presence check (no weight views constructed) for whether `model` carries a native MTP head.
    public static func isSupported(by model: LanguageModel) -> Bool {
        let weights = model.weights
        let index = weights.architecture.layerCount
        let prefix = "blk.\(index).nextn."
        return weights.contains(prefix + "eh_proj.weight")
            && weights.architecture.attentionSlot(ofLayer: index) != nil
    }

    /// `nil` for a checkpoint that carries no head: the trunk's blocks are `architecture.layerCount`, and the head is the
    /// block after them, with its `nextn` tensors.
    public init?(of model: LanguageModel) throws(EngineError) {
        let weights = model.weights
        let index = weights.architecture.layerCount
        let prefix = "blk.\(index).nextn."
        guard weights.contains(prefix + "eh_proj.weight"),
            let slot = weights.architecture.attentionSlot(ofLayer: index)
        else { return nil }
        block = try TransformerLayer(
            layer: index, of: weights, dispatcher: model.dispatcher, support: model.support)
        projection = try weights.view(of: prefix + "eh_proj.weight")
        embeddingNorm = try weights.view(of: prefix + "enorm.weight")
        hiddenNorm = try weights.view(of: prefix + "hnorm.weight")
        outputNorm = try weights.view(of: prefix + "shared_head_norm.weight")
        cacheSlot = slot
        blockIndex = index
    }

    /// The shape of the cache the head's block keeps its keys and values in: its own, beside the trunk's.
    public func cacheShape(of model: LanguageModel, capacity: Int) throws(EngineError) -> KeyValueCacheShape {
        let architecture = model.architecture
        return try KeyValueCacheShape(
            layerCount: cacheSlot + 1, keyValueHeadCount: architecture.keyValueHeadCount,
            headDimension: architecture.headDimension, capacity: capacity, storage: .none(.float32),
            budgetBytes: Int.max)
    }

    /// Compact single-layer FP16 KV cache shape for ``CompiledDraftHead`` (remapped to layer 0).
    /// Reduces a 4096-context Qwen3.5/3.8 head cache from ~295 MB (9 FP32 layers) to ~16 MB (1 FP16 layer).
    public func compiledCacheShape(
        of model: LanguageModel, capacity: Int
    ) throws(EngineError) -> KeyValueCacheShape {
        let architecture = model.architecture
        return try KeyValueCacheShape(
            layerCount: 1, keyValueHeadCount: architecture.keyValueHeadCount,
            headDimension: architecture.headDimension, capacity: capacity, storage: .none(.float16),
            budgetBytes: Int.max)
    }

    /// `[enorm(embedding(token)); hnorm(hidden)]`, the row `eh_proj` reads, computed on the host: two rows of the model's
    /// width, and the one place both the per-operation head and the compiled one take it from.
    func joined(hidden: TensorView, token: Int, model: LanguageModel) throws(EngineError) -> [Float] {
        let halves = try self.halves(hidden: hidden, token: token, model: model)
        return halves.embedding + halves.hidden
    }

    /// The two halves of the joined row, each normalised by its own gain; separate so that a probe can try other orders.
    func halves(
        hidden: TensorView, token: Int, model: LanguageModel
    ) throws(EngineError) -> (embedding: [Float], hidden: [Float]) {
        let epsilon = model.architecture.normEpsilon
        return (
            Self.normalise(
                try Self.embedding(of: token, model: model), try embeddingNorm.materialisedFloat32(), epsilon),
            Self.normalise(try hidden.materialisedFloat32(), try hiddenNorm.materialisedFloat32(), epsilon)
        )
    }

    /// The token's embedding row, scaled as the trunk scales it.
    /// The row decoded, then each element times the embedding scale: `LanguageModel.gather`'s arithmetic.
    static func embedding(of token: Int, model: LanguageModel) throws(EngineError) -> [Float] {
        guard token >= 0, token < model.architecture.vocabularySize else {
            throw EngineError.shapeMismatch(expected: [model.architecture.vocabularySize], actual: [token])
        }
        let table = try model.weights.view(of: model.embeddingName)
        var decoded = MutableTensor(
            dataType: .float32, shape: try TensorShape([model.architecture.embeddingDimension]))
        try BlockDequantiser.dequantise(try table.rows(token ..< (token + 1)), into: &decoded)
        let scale = model.support.embeddingScale
        return try decoded.toFloat32Array().map { $0 * scale }
    }

    /// A column of `values`, one position of a projection's input.
    static func column(_ values: [Float]) throws(EngineError) -> MutableTensor {
        var column = MutableTensor(dataType: .float32, shape: try TensorShape([values.count, 1]))
        column.withMutableSpan(of: Float.self) { span in
            for index in values.indices { span[index] = values[index] }
        }
        return column
    }

    /// `rmsnorm(x) · gain`, the expression the trunk's normalisation evaluates, epsilon inside the root.
    static func normalise(_ values: [Float], _ gain: [Float], _ epsilon: Float) -> [Float] {
        var sum: Float = 0
        for value in values { sum += value * value }
        let scale = 1 / sqrtf(sum / Float(values.count) + epsilon)
        return values.indices.map { values[$0] * scale * gain[$0] }
    }

    /// The head's logits for the token after `token`, given the trunk's normalised `hidden` state before it, through the
    /// per-operation path.
    func logits(
        hidden: TensorView, token: Int, position: Int, model: LanguageModel, cache: any KeyValueCache
    ) throws(EngineError) -> [Float] {
        try logits(
            joined: try joined(hidden: hidden, token: token, model: model), position: position, model: model,
            cache: cache)
    }

    /// The head's logits from a joined row already built: `eh_proj`, the block, the shared normalisation and projection.
    func logits(
        joined input: [Float], position: Int, model: LanguageModel, cache: any KeyValueCache
    ) throws(EngineError) -> [Float] {
        let row = try Self.column(input)
        let projection = try MatrixMultiplyRequest(input: try row.view(), weights: projection)
        var projected = MutableTensor(dataType: .float32, shape: projection.outputShape)
        try model.dispatcher.backend(for: projection.descriptor).matrixMultiply(projection, into: &projected)
        let state = try block.forward(hidden: try projected.view(), positions: [position], cache: cache)
        let norm = try NormalisationRequest(
            input: try state.view(), gain: outputNorm, epsilon: model.architecture.normEpsilon)
        var normalised = MutableTensor(dataType: .float32, shape: state.shape)
        try model.dispatcher.backend(for: norm.descriptor).rmsNorm(norm, into: &normalised)
        return try model.project(try normalised.view(), scratch: nil).toFloat32Array()
    }
}

/// Greedy decoding of a hybrid model with its draft head proposing one token ahead.
///
/// A round verifies two tokens at once: the token the trunk chose last, and the head's guess at the one after. If the
/// trunk agrees with the guess, both are kept and the round advanced two positions for one trunk pass; if not, the trunk's
/// own choice is kept and the guess undone. A recurrent state cannot be cut back, so undoing it restores the checkpoint the
/// round took before it ran and replays the one kept token. The tokens are exactly greedy decoding's, by construction: every
/// token emitted is the trunk's argmax over the context before it; the head only decides how many are computed at once.
///
/// The head runs as one compiled region when it is given one (`HybridDraftHead.compiled(for:over:)`, over a device cache shaped
/// by `cacheShape(of:capacity:)`), and on the host's per-operation path otherwise. The trunk's verify pass is a compiled two-token prompt chunk when the
/// model has one (`preparingPrefill(widths: [2])`). On the GPU, compile that chunk under the Metal backend's
/// `MetalKernel.projectsTwoPositionsByGEMV` so its projections read each weight once for both tokens, as a decode step does. Neither is yet what would make this faster than chained decoding; see
/// roadmap 0025. The cache's final state is not promised to match a plain run's: a round that accepts its guess has folded
/// in a token a plain run stopping there would not have.
public struct HybridSpeculativeDecoding: Sendable {
    public let model: LanguageModel
    public let head: HybridDraftHead

    /// The head as one region, used whenever it accepts the head's cache; the per-operation path otherwise.
    public let compiledHead: CompiledDraftHead?

    /// The trunk's verify pass with its output projection inside, used whenever it accepts the cache.
    public let verifier: CompiledHybridVerify?

    public struct Outcome: Sendable {
        public let tokens: [Int]
        public let proposed: Int
        public let accepted: Int
        /// Rejections undone from a state the verify pass saved itself, with no step replayed.
        public let restoredWithoutReplay: Int
    }

    public init(
        model: LanguageModel, head: HybridDraftHead, compiledHead: CompiledDraftHead? = nil,
        verifier: CompiledHybridVerify? = nil
    ) {
        self.model = model
        self.head = head
        self.compiledHead = compiledHead
        self.verifier = verifier
    }

    /// Both rows' greedy tokens and normalised states for a verify pass over `tokens` at `position`.
    private func verify(
        _ tokens: [Int], from position: Int, cache: any KeyValueCache
    ) throws(EngineError) -> (choices: [Int], states: MutableTensor) {
        if let verifier, verifier.accepts(cache) {
            return try verifier.verifyGreedy(tokens, from: position, cache: cache)
        }
        let states = try states(tokens, from: position, cache: cache)
        return (
            try (0 ..< tokens.count).map { (index) throws(EngineError) in try greedy(try row(states, index)) }, states
        )
    }

    private func draftGreedy(
        hidden: TensorView, token: Int, position: Int, cache: any KeyValueCache
    ) throws(EngineError) -> Int {
        if let compiledHead, compiledHead.accepts(cache) {
            return try compiledHead.greedy(hidden: hidden, token: token, position: position, cache: cache)
        }
        return SamplingPolicy.argmax(
            try head.logits(hidden: hidden, token: token, position: position, model: model, cache: cache))
    }

    private func advanceHead(
        hidden: TensorView, token: Int, position: Int, cache: any KeyValueCache
    ) throws(EngineError) {
        if let compiledHead, compiledHead.accepts(cache) {
            try compiledHead.advance(hidden: hidden, token: token, position: position, cache: cache)
            return
        }
        _ = try head.logits(hidden: hidden, token: token, position: position, model: model, cache: cache)
    }

    /// The trunk's normalised states for `tokens` at `positions`, greedily chunking across compiled prefill widths.
    private func states(
        _ tokens: [Int], from position: Int, cache: any KeyValueCache
    ) throws(EngineError) -> MutableTensor {
        let positions = Array(position ..< (position + tokens.count))
        if let prefill = model.compiledPrefills[tokens.count], prefill.accepts(cache) {
            return try prefill.normalisedStates(tokens: tokens, positions: positions, cache: cache)
        }
        let sortedWidths = model.compiledPrefills.keys
            .filter { $0 > 1 && $0 <= tokens.count && model.compiledPrefills[$0]?.accepts(cache) == true }
            .sorted(by: >)
        if !sortedWidths.isEmpty {
            var offset = 0
            var lastStates: MutableTensor?
            while offset < tokens.count {
                let remaining = tokens.count - offset
                if let w = sortedWidths.first(where: { $0 <= remaining }),
                    let prefill = model.compiledPrefills[w]
                {
                    let end = offset + w
                    lastStates = try prefill.normalisedStates(
                        tokens: Array(tokens[offset ..< end]),
                        positions: Array(positions[offset ..< end]),
                        cache: cache)
                    offset = end
                } else {
                    lastStates = try model.normalisedStates(
                        tokens: Array(tokens[offset...]),
                        positions: Array(positions[offset...]),
                        cache: cache, scratch: nil)
                    offset = tokens.count
                }
            }
            if let lastStates { return lastStates }
        }
        return try model.normalisedStates(
            tokens: tokens, positions: positions, cache: cache, scratch: nil)
    }

    private func row(_ states: MutableTensor, _ index: Int) throws(EngineError) -> TensorView {
        try states.view(named: "states").rows(index ..< (index + 1))
    }

    private func greedy(_ hidden: TensorView) throws(EngineError) -> Int {
        SamplingPolicy.argmax(try model.project(hidden, scratch: nil).toFloat32Array())
    }

    private func prefillPromptAndFirstToken(
        prompt: [Int], cachedPrefixCount: Int, cache: any KeyValueCache
    ) throws(EngineError) -> (hidden: TensorView, next: Int) {
        let clampedPrefix = Swift.max(0, Swift.min(cachedPrefixCount, prompt.count - 1))
        let suffix = Array(prompt[clampedPrefix...])
        if suffix.count >= 2, model.compiledPrefills[suffix.count] == nil,
            let verifier, verifier.accepts(cache)
        {
            try prefillCompiledLead(
                suffix: suffix, count: suffix.count - 2, basePosition: clampedPrefix,
                verifier: verifier, cache: cache)
            let lead = suffix.count - 2
            let (tailChoices, tailStates) = try verifier.verifyGreedy(
                [suffix[lead], suffix[lead + 1]], from: clampedPrefix + lead, cache: cache)
            return (try row(tailStates, 1), tailChoices[1])
        }
        let prompted = try states(suffix, from: clampedPrefix, cache: cache)
        let lastRow = prompted.shape.dimensions.count >= 2 ? prompted.shape.dimensions[1] - 1 : 0
        let hidden = try row(prompted, lastRow)
        return (hidden, try greedy(hidden))
    }

    private func prefillCompiledLead(
        suffix: [Int], count: Int, basePosition: Int,
        verifier: CompiledHybridVerify, cache: any KeyValueCache
    ) throws(EngineError) {
        guard count > 0 else { return }
        let sortedWidths = model.compiledPrefills.keys
            .filter { $0 > 1 && $0 <= count && model.compiledPrefills[$0]?.accepts(cache) == true }
            .sorted(by: >)
        var offset = 0
        while offset < count {
            let remaining = count - offset
            if let width = sortedWidths.first(where: { $0 <= remaining }),
                let prefill = model.compiledPrefills[width]
            {
                let end = offset + width
                _ = try prefill.normalisedStates(
                    tokens: Array(suffix[offset ..< end]),
                    positions: Array((basePosition + offset) ..< (basePosition + end)),
                    cache: cache)
                offset = end
            } else if remaining >= 2 {
                _ = try verifier.verifyGreedy(
                    [suffix[offset], suffix[offset + 1]], from: basePosition + offset, cache: cache)
                offset += 2
            } else {
                _ = try model.logitsOfLastPosition(
                    tokens: [suffix[offset]], positions: [basePosition + offset], cache: cache)
                offset += 1
            }
        }
    }

    public func generate(
        prompt: [Int], maximumTokens: Int, stopTokens: Set<Int> = [],
        cache: any RecurrentStateRewinding, headCache: any KeyValueCache,
        cachedPrefixCount: Int = 0,
        onToken: ((Int) -> Bool)? = nil
    ) throws(EngineError) -> Outcome {
        guard !prompt.isEmpty, maximumTokens >= 1 else {
            throw EngineError.shapeMismatch(expected: [1], actual: [Swift.min(prompt.count, maximumTokens)])
        }
        var (hidden, next) = try prefillPromptAndFirstToken(
            prompt: prompt, cachedPrefixCount: cachedPrefixCount, cache: cache)
        var emitted = [next]
        var position = prompt.count
        var headPosition = prompt.count - 1
        var proposed = 0
        var accepted = 0
        var restoredWithoutReplay = 0
        var stoppedByCallback = (onToken?(next) == false)
        var verifySaves: Bool?
        func finished() -> Bool {
            stoppedByCallback || emitted.count >= maximumTokens || stopTokens.contains(emitted[emitted.count - 1])
        }
        func emit(_ token: Int) {
            emitted.append(token)
            if let onToken, !onToken(token) { stoppedByCallback = true }
        }
        while !finished() {
            let guess = try draftGreedy(hidden: hidden, token: next, position: headPosition, cache: headCache)
            headPosition += 1
            proposed += 1
            let before = cache.statePosition
            if verifySaves != true { try cache.saveCheckpoint() }
            let (choices, verified) = try verify([next, guess], from: position, cache: cache)
            let saved = cache.checkpointPosition == before + 1
            if verifySaves == nil { verifySaves = saved }
            guard saved || verifySaves == false else {
                throw EngineError.unsupportedArchitecture(
                    feature: "a speculative round with nothing to return to",
                    detail: "the verify pass saved the state after its first token before, and this time did not")
            }
            let first = choices[0]
            if first == guess {
                accepted += 1
                try advanceHead(
                    hidden: try row(verified, 0), token: guess, position: headPosition, cache: headCache)
                headPosition += 1
                emit(guess)
                if finished() { break }
                hidden = try row(verified, 1)
                next = choices[1]
                emit(next)
                position += 2
            } else {
                try cache.restoreCheckpoint()
                if saved {
                    restoredWithoutReplay += 1
                } else {
                    _ = try model.logitsOfLastPosition(tokens: [next], positions: [position], cache: cache)
                }
                hidden = try row(verified, 0)
                next = first
                emit(next)
                position += 1
            }
        }
        return Outcome(
            tokens: emitted, proposed: proposed, accepted: accepted,
            restoredWithoutReplay: restoredWithoutReplay)
    }
}
