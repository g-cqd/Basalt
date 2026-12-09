import Foundation

/// Multimodal prompt prefill & generation extensions for ``LanguageModel``: splices vision/audio
/// embedding sequences (`[embeddingDimension, M]` FP32 from `VisionEncoder`) directly into the
/// transformer residual stream alongside text token embeddings, advancing the KV cache and
/// returning next-token logits or streaming tokens identically to text-only decoding.
extension LanguageModel {
    /// Runs the transformer stack over a pre-embedded hidden state tensor (`[embeddingDimension, T]`
    /// FP32) at `positions`, updating `cache` and returning the final-normalised hidden states.
    public func normalisedStatesFromEmbeddings(
        _ embeddings: consuming MutableTensor,
        positions: [Int],
        cache: any DecoderCache,
        scratch: ScratchArena? = nil
    ) throws(EngineError) -> MutableTensor {
        // @dl:accept -- multimodal pre-embedded forward loop intentionally mirrors LanguageModel.normalisedStates without shifting its baseline
        let width = architecture.embeddingDimension
        guard embeddings.shape.dimensions.count == 2,
            embeddings.shape.dimensions[0] == width,
            embeddings.shape.dimensions[1] == positions.count,
            !positions.isEmpty
        else {
            throw EngineError.shapeMismatch(
                expected: [width, positions.count], actual: embeddings.shape.dimensions)
        }
        try cacheRequirements.validate(cache, tokenCount: positions.count)
        let recurrent = try cacheRequirements.hostRecurrentState(in: cache)
        return try executeEmbeddingPass(
            initialHidden: embeddings, positions: positions, cache: cache,
            advanceRecurrent: { recurrent?.advance(by: $0) }, scratch: scratch)
    }

    private func executeEmbeddingPass(
        initialHidden: consuming MutableTensor,
        positions: [Int],
        cache: any DecoderCache,
        advanceRecurrent: (Int) -> Void,
        scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        var state = initialHidden
        do throws(EngineError) {
            for idx in layers.indices {
                let input = try state.view(named: "mm_hidden")
                let step = try layers[idx]
                    .forward(
                        hidden: input, positions: positions, cache: cache, scratch: scratch)
                scratch?.give(state)
                state = step
            }
            advanceRecurrent(positions.count)
            let finalInput = try state.view(named: "mm_out")
            let result = try normalise(finalInput, scratch: scratch)
            scratch?.give(state)
            return result
        } catch {
            cache.invalidateAfterFailure()
            throw error
        }
    }

    /// Concatenates interleaved text-token and image-embedding ``MultimodalPromptSegment``s into one
    /// `[embeddingDimension, totalPositions]` FP32 hidden-state matrix, prefills `cache`, and returns
    /// next-token logits for the final position plus the total number of prompt positions consumed.
    public func prefillMultimodalSegments(
        _ segments: [MultimodalPromptSegment],
        cache: any DecoderCache,
        startPosition: Int = 0,
        scratch: ScratchArena? = nil
    ) throws(EngineError) -> (logits: [Float], totalPositions: Int) {
        let width = architecture.embeddingDimension
        var combined: [Float] = []
        var totalTokens = 0

        for segment in segments {
            switch segment {
                case .tokens(let ids):
                    guard !ids.isEmpty else { continue }
                    let emb = try embed(ids, scratch: scratch)
                    combined.append(contentsOf: try emb.toFloat32Array())
                    scratch?.give(emb)
                    totalTokens += ids.count
                case .embeddings(let tensor):
                    guard tensor.shape.dimensions.count == 2,
                        tensor.shape.dimensions[0] == width
                    else {
                        throw EngineError.shapeMismatch(
                            expected: [width, tensor.shape.dimensions.last ?? 0],
                            actual: tensor.shape.dimensions)
                    }
                    let count = tensor.shape.dimensions[1]
                    guard count > 0 else { continue }
                    combined.append(contentsOf: try tensor.toFloat32Array())
                    totalTokens += count
            }
        }

        guard totalTokens > 0 else {
            throw EngineError.shapeMismatch(expected: [width, 1], actual: [width, 0])
        }
        let hidden = try RHTStateCodec.makeFloatTensor(combined, shape: [width, totalTokens])
        let positions = Array(startPosition ..< (startPosition + totalTokens))
        let normalised = try normalisedStatesFromEmbeddings(
            hidden, positions: positions, cache: cache, scratch: scratch)
        let last = try normalised.view(named: "normalised").rows((totalTokens - 1) ..< totalTokens)
        let logits = try projectAfterForward(last, cache: cache, scratch: scratch).toFloat32Array()
        return (logits, totalTokens)
    }

    /// Generates up to `maximumTokens` autoregressive tokens conditioned on interleaved text and
    /// image embeddings (`segments`), using the compiled single-token Metal decoder after prefill!
    public func generateMultimodal(
        segments: [MultimodalPromptSegment],
        options: GenerationOptions,
        cache: any DecoderCache,
        onToken: ((Int) -> Bool)? = nil,
        onLogprob: ((TokenLogprob) -> Void)? = nil
    ) throws(EngineError) -> (tokens: [Int], promptPositions: Int) {
        let (firstLogits, promptLen) = try prefillMultimodalSegments(segments, cache: cache)
        var history: [Int] = segments.flatMap { segment -> [Int] in
            if case .tokens(let ids) = segment { ids } else { [] }
        }
        var emitted: [Int] = []
        var generator = SeededGenerator(seed: options.seed)
        var currentLogits = firstLogits
        var position = promptLen

        while emitted.count < options.maximumTokens {
            let raw = options.logprobs == nil ? [] : currentLogits
            options.logitBias.apply(to: &currentLogits)
            options.penalties.apply(to: &currentLogits, history: history)
            options.dry.apply(to: &currentLogits, history: history)
            options.logitBias.enforceBans(on: &currentLogits)
            let next = options.policy.token(from: currentLogits, using: &generator)
            let logprob = options.logprobs.map { TokenLogprob.of(next, in: raw, top: $0) }
            history.append(next)
            emitted.append(next)
            let keepGoing = onToken?(next) ?? true
            if let logprob { onLogprob?(logprob) }
            if !keepGoing || options.stopTokens.contains(next) || emitted.count >= options.maximumTokens {
                break
            }
            currentLogits = try logitsOfLastPosition(
                tokens: [next], positions: [position], cache: cache)
            position += 1
        }
        return (emitted, promptLen)
    }
}
