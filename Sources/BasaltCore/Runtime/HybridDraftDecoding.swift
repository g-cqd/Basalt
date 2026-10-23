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

    /// The head's logits for the token after `token`, given the trunk's normalised `hidden` state before it.
    func logits(
        hidden: TensorView, token: Int, position: Int, model: LanguageModel, cache: any KeyValueCache
    ) throws(EngineError) -> [Float] {
        let architecture = model.architecture
        let width = architecture.embeddingDimension
        var embedded = MutableTensor(dataType: .float32, shape: try TensorShape([width, 1]))
        var row = MutableTensor(dataType: .float32, shape: try TensorShape([width]))
        try LanguageModel.gather(
            token: token, from: try model.weights.view(of: model.embeddingName),
            scale: model.support.embeddingScale, index: 0, into: &embedded, row: &row)
        let carried = try Self.copy(hidden)
        let joined =
            try normalise(embedded, embeddingNorm, model).toFloat32Array()
            + normalise(carried, hiddenNorm, model).toFloat32Array()
        let state = try block.forward(
            hidden: try project(try Self.copy(joined).view(), projection, model).view(),
            positions: [position], cache: cache)
        let normalised = try normalise(state, outputNorm, model)
        return try model.project(try normalised.view(), scratch: nil).toFloat32Array()
    }

    private static func copy(_ view: TensorView) throws(EngineError) -> MutableTensor {
        try copy(try view.materialisedFloat32())
    }

    private static func copy(_ values: [Float]) throws(EngineError) -> MutableTensor {
        var tensor = MutableTensor(dataType: .float32, shape: try TensorShape([values.count, 1]))
        tensor.withMutableSpan(of: Float.self) { span in
            for index in values.indices { span[index] = values[index] }
        }
        return tensor
    }

    private func normalise(
        _ input: MutableTensor, _ gain: TensorView, _ model: LanguageModel
    ) throws(EngineError) -> MutableTensor {
        let request = try NormalisationRequest(
            input: try input.view(), gain: gain, epsilon: model.architecture.normEpsilon)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        try model.dispatcher.backend(for: request.descriptor).rmsNorm(request, into: &output)
        return output
    }

    private func project(
        _ input: TensorView, _ weights: TensorView, _ model: LanguageModel
    ) throws(EngineError) -> MutableTensor {
        let request = try MatrixMultiplyRequest(input: input, weights: weights)
        var output = MutableTensor(dataType: .float32, shape: request.outputShape)
        try model.dispatcher.backend(for: request.descriptor).matrixMultiply(request, into: &output)
        return output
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
            let (logits, states) = try verifier.verify(tokens, from: position, cache: cache)
            return (logits.map(SamplingPolicy.argmax), states)
        }
        let states = try states(tokens, from: position, cache: cache)
        return (
            try (0 ..< tokens.count).map { (index) throws(EngineError) in try greedy(try row(states, index)) }, states
        )
    }

    private func draft(
        hidden: TensorView, token: Int, position: Int, cache: any KeyValueCache
    ) throws(EngineError) -> [Float] {
        if let compiledHead, compiledHead.accepts(cache) {
            return try compiledHead.logits(hidden: hidden, token: token, position: position, cache: cache)
        }
        return try head.logits(hidden: hidden, token: token, position: position, model: model, cache: cache)
    }

    /// The trunk's normalised states for `tokens` at `positions`: a compiled chunk of exactly that width if there is one.
    private func states(
        _ tokens: [Int], from position: Int, cache: any KeyValueCache
    ) throws(EngineError) -> MutableTensor {
        let positions = Array(position ..< (position + tokens.count))
        if let prefill = model.compiledPrefills[tokens.count], prefill.accepts(cache) {
            return try prefill.normalisedStates(tokens: tokens, positions: positions, cache: cache)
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

    public func generate(
        prompt: [Int], maximumTokens: Int, stopTokens: Set<Int> = [],
        cache: any RecurrentStateRewinding, headCache: any KeyValueCache
    ) throws(EngineError) -> Outcome {
        guard !prompt.isEmpty, maximumTokens >= 1 else {
            throw EngineError.shapeMismatch(expected: [1], actual: [Swift.min(prompt.count, maximumTokens)])
        }
        let prompted = try states(prompt, from: 0, cache: cache)
        var hidden = try row(prompted, prompt.count - 1)
        var next = try greedy(hidden)
        var emitted = [next]
        var position = prompt.count
        var headPosition = prompt.count - 1
        var proposed = 0
        var accepted = 0
        var restoredWithoutReplay = 0
        // Learned from the first round: whether the verify pass leaves the state after its first token in the checkpoint
        // (a region compiled under the backend's saving knob), so that no round copies the state beforehand.
        var verifySaves: Bool?
        func finished() -> Bool {
            emitted.count >= maximumTokens || stopTokens.contains(emitted[emitted.count - 1])
        }
        while !finished() {
            let guess = SamplingPolicy.argmax(
                try draft(hidden: hidden, token: next, position: headPosition, cache: headCache))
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
                // The head's own cache gets the position it skipped, so its next proposal attends over all of them.
                _ = try draft(
                    hidden: try row(verified, 0), token: guess, position: headPosition, cache: headCache)
                headPosition += 1
                emitted.append(guess)
                if finished() { break }
                hidden = try row(verified, 1)
                next = choices[1]
                emitted.append(next)
                position += 2
            } else if saved {
                // The verify pass left the state after the kept token: return to it, nothing to replay.
                try cache.restoreCheckpoint()
                restoredWithoutReplay += 1
                hidden = try row(verified, 0)
                next = first
                emitted.append(next)
                position += 1
            } else {
                try cache.restoreCheckpoint()
                // The kept token alone, through the compiled decode step when there is one; its result is already known.
                _ = try model.logitsOfLastPosition(tokens: [next], positions: [position], cache: cache)
                hidden = try row(verified, 0)
                next = first
                emitted.append(next)
                position += 1
            }
        }
        return Outcome(
            tokens: emitted, proposed: proposed, accepted: accepted,
            restoredWithoutReplay: restoredWithoutReplay)
    }
}
