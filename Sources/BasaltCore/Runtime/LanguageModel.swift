import func Foundation.tanhf

/// A whole decoder-only transformer: token identifiers in, logits out. `Sendable`: two tasks may call `forward` at once provided they pass different caches, since a generation's only mutable state lives in the cache.
public struct LanguageModel: Sendable {
    public let architecture: ArchitectureMetadata

    public let support: ArchitectureSupport

    let weights: ModelWeights
    let dispatcher: BackendDispatcher
    let layers: [TransformerLayer]
    let cacheRequirements: DecoderCacheRequirements

    let embeddingName: String

    let outputNormName: String

    let outputName: String

    /// The whole decode step compiled into one region, or `nil` when running one operation at a time — `nil` is not a failure, just the default/fallback state.
    public internal(set) var compiledDecoder: CompiledDecoder?

    /// A compiled region per prompt-chunk width, keyed by width because a region's geometry (and thus which widths need their own) is resolved when it compiles.
    public internal(set) var compiledPrefills: [Int: CompiledPrefill] = [:]

    /// Keyed by batch size (`2...8`): weight-sharing multi-sequence decode regions.
    public internal(set) var compiledBatchedDecodes: [Int: CompiledBatchedDecode] = [:]

    /// Optional `F_NOCACHE` direct-I/O MoE expert bank when the model's expert weights exceed safe RAM.
    public let expertBank: TieredExpertBank?

    /// Optional `qwen4exp` Manifold-Constrained Hyper-Connections configuration parsed from metadata.
    public let hyperConnectionConfig: HyperConnectionConfig?

    /// Optional `qwen4exp` QSA / NSA sparse attention indexer configuration parsed from metadata.
    public let sparseAttentionConfig: SparseAttentionIndexerConfig?

    /// Optional `qwen4exp` Engram N-gram Hash PLE configuration parsed from metadata.
    public let engramConfig: EngramConfig?

    /// Optional heterogeneous prefill offload (e.g., `ANEMultiLayerPrefillOffload` using `ANESharedEventPair`
    /// zero-copy hardware events or `ChannelSplitANEFFN`), keyed by chunk token count.
    public var prefillOffloads: [Int: any PrefillFeedForwardOffload] = [:]

    /// Whether the head and embedding are the same tensor — halves the memory budget for the output projection when true, and is what a "missing" `output.weight` actually means.
    public var tiesWordEmbeddings: Bool { outputName == embeddingName }

    private static let conventions: [(embedding: String, norm: String, head: String)] = [
        ("token_embd.weight", "output_norm.weight", "output.weight"),
        ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight")
    ]

    /// `layerCount` under the checkpoint's own count only makes sense for a speculative draft model: every proposal is reverified by the full model, so a truncated stack is a legitimate proposer but never a legitimate answer.
    public init(
        weights: ModelWeights, dispatcher: BackendDispatcher, layerCount: Int? = nil,
        scaling: RotaryScaling? = nil, allowLayerVariation: Bool = false,
        expertBank: TieredExpertBank? = nil
    ) throws(EngineError) {
        let depth = layerCount ?? weights.architecture.layerCount
        guard depth > 0, depth <= weights.architecture.layerCount else {
            throw EngineError.invalidShape(dimensions: [depth, weights.architecture.layerCount])
        }
        let support = try ArchitectureSupport(
            of: weights, scaling: scaling, allowLayerVariation: allowLayerVariation)

        var resolved: (embedding: String, norm: String, head: String)?
        for convention in Self.conventions where weights.contains(convention.embedding) {
            resolved = convention
            break
        }
        guard let convention = resolved else {
            throw EngineError.missingTensor(name: Self.conventions[0].embedding)
        }
        guard weights.contains(convention.norm) else {
            throw EngineError.missingTensor(name: convention.norm)
        }
        // Two signals, both needed: head-tensor absence alone can't be trusted (a defaulted-false ties flag looks like a stated one), but when the flag IS set it wins even if a head tensor also shipped.
        let head =
            weights.contains(convention.head) && !weights.architecture.tiesWordEmbeddings
            ? convention.head : convention.embedding
        try Self.checkHeadLayout(of: head, in: weights)

        var layers: [TransformerLayer] = []
        layers.reserveCapacity(depth)
        for index in 0 ..< depth {
            layers.append(
                try TransformerLayer(
                    layer: index, of: weights, dispatcher: dispatcher, support: support, expertBank: expertBank))
        }

        self.cacheRequirements = try DecoderCacheRequirements(
            architecture: weights.architecture, depth: depth, support: support)
        let family = weights.architecture.architecture
        self.hyperConnectionConfig = try HyperConnectionConfig.resolve(
            from: weights.metadata, family: family)
        self.sparseAttentionConfig = try SparseAttentionIndexerConfig.resolve(
            from: weights.metadata, family: family)
        self.engramConfig = try EngramConfig.resolve(from: weights.metadata, family: family)
        self.architecture = weights.architecture
        self.support = support
        self.weights = weights
        self.dispatcher = dispatcher
        self.expertBank = expertBank
        self.layers = layers
        self.embeddingName = convention.embedding
        self.outputNormName = convention.norm
        self.outputName = head
        // Never compiled here — that can invoke a model compiler on some backends, which doesn't belong in a synchronous initialiser; `preparingDecode(over:)` is the hook.
        self.compiledDecoder = nil
    }

    /// Checks the head tensor is `vocabularySize` rows of `embeddingDimension` — the layout the GEMM's leading-axis contraction needs; a wrong orientation at a square-ish shape produces silently wrong logits, not an error.
    private static func checkHeadLayout(
        of name: String, in weights: ModelWeights
    ) throws(EngineError) {
        let descriptor = try weights.descriptor(of: name)
        let width = weights.architecture.embeddingDimension
        let vocabulary = weights.architecture.vocabularySize
        let rows = descriptor.shape.dimensions.dropFirst().reduce(1, *)
        guard descriptor.shape.leadingDimension == width, rows == vocabulary else {
            throw EngineError.shapeMismatch(
                expected: [width, vocabulary],
                actual: [descriptor.shape.leadingDimension, rows])
        }
    }

    public var layerCount: Int { layers.count }

    /// Returns logits for every position, not just the last — needed for speculative verification; a prefill that only wants the last row should call `logitsOfLastPosition(tokens:positions:cache:scratch:)` instead, which is far cheaper.
    ///
    /// Fast path:
    /// - Single-token calls dispatch directly to `compiledDecoder` (1 command buffer instead of eager per-layer fallback).
    /// - Multi-token calls dispatch to `compiledPrefills[tokens.count]` when available (and not KV-shared-pruned,
    ///   since speculative verification requires every row's normalised state, not just the last row).
    public func forward(
        tokens: [Int], positions: [Int], cache: any DecoderCache,
        scratch: ScratchArena? = nil
    ) throws(EngineError) -> MutableTensor {
        guard tokens.count == positions.count, !tokens.isEmpty else {
            throw EngineError.shapeMismatch(expected: [positions.count], actual: [tokens.count])
        }
        let uniform = cache as? any KeyValueCache
        if let uniform, tokens.count == 1, let decoder = compiledDecoder, decoder.accepts(uniform) {
            try cacheRequirements.validate(cache, tokenCount: 1)
            let logits = try decoder.logits(token: tokens[0], position: positions[0], cache: uniform)
            var out = MutableTensor(
                dataType: .float32, shape: try TensorShape([architecture.vocabularySize, 1]))
            out.withMutableSpan(of: Float.self) { dst in
                for i in 0 ..< logits.count { dst[i] = logits[i] }
            }
            return out
        }
        let normalised: MutableTensor
        if let uniform, let prefill = compiledPrefills[tokens.count],
            prefill.accepts(uniform), prefill.sharedTail == nil
        {
            try cacheRequirements.validate(cache, tokenCount: tokens.count)
            normalised = try prefill.normalisedStates(
                tokens: tokens, positions: positions, cache: uniform)
        } else {
            normalised = try normalisedStates(
                tokens: tokens, positions: positions, cache: cache, scratch: scratch)
        }
        return try projectAfterForward(
            try normalised.view(named: "normalised"), cache: cache, scratch: scratch)
    }

    /// The residual stream after every block and the final normalisation. Internal (not private): this is exactly the computation a compiled prefill region replaces, so the fallback path must stay identical to it.
    func normalisedStates(
        tokens: [Int], positions: [Int], cache: any DecoderCache, scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        var ignored: [Int: MutableTensor] = [:]
        return try normalisedStates(
            tokens: tokens, positions: positions, cache: cache, scratch: scratch,
            captureLayerInputs: [], captured: &ignored)
    }

    /// Runs a forward pass returning `output_norm` (`[dim, tokens]`) AND requested target-layer input
    /// hidden states (`t_layer_inp[layer]`) WITHOUT projecting the LM head — lets DFlash2 prefill
    /// project only the final prompt token and lets Metal DFlash2 verify run GPU-fused greedy argmax.
    public func normalisedStatesWithLayerInputs(
        tokens: [Int], positions: [Int], cache: any DecoderCache,
        captureLayerInputs: [Int], scratch: ScratchArena? = nil
    ) throws(EngineError) -> (normalised: MutableTensor, layerInputs: [Int: MutableTensor]) {
        guard tokens.count == positions.count, !tokens.isEmpty else {
            throw EngineError.shapeMismatch(expected: [positions.count], actual: [tokens.count])
        }
        let sortedTaps = Array(Set(captureLayerInputs)).sorted()
        let normalised: MutableTensor
        var captured: [Int: MutableTensor] = [:]
        if let uniform = cache as? any KeyValueCache,
            let prefill = compiledPrefills[tokens.count],
            prefill.accepts(uniform), prefill.sharedTail == nil,
            Set(sortedTaps).isSubset(of: Set(prefill.capturedLayers))
        {
            try cacheRequirements.validate(cache, tokenCount: tokens.count)
            let result = try prefill.normalisedStatesAndTaps(
                tokens: tokens, positions: positions, cache: uniform)
            normalised = result.normalised
            for layer in sortedTaps {
                if let tap = result.taps[layer] { captured[layer] = tap }
            }
        } else {
            normalised = try normalisedStates(
                tokens: tokens, positions: positions, cache: cache, scratch: scratch,
                captureLayerInputs: sortedTaps, captured: &captured)
        }
        return (normalised, captured)
    }

    /// Projects a single final row (`[dim, 1]`) of `normalised` (`[dim, tokens]`) through the LM head.
    public func projectLastRowAfterForward(
        _ normalised: MutableTensor, cache: any DecoderCache, scratch: ScratchArena? = nil
    ) throws(EngineError) -> [Float] {
        let dim = architecture.embeddingDimension
        let rows = normalised.shape.dimensions.count > 1 ? normalised.shape.dimensions[1] : 1
        if rows <= 1 {
            let logits = try projectAfterForward(
                try normalised.view(named: "normalised"), cache: cache, scratch: scratch)
            return try logits.toFloat32Array()
        }
        let all = try normalised.toFloat32Array()
        var lastRow = MutableTensor(dataType: .float32, shape: try TensorShape([dim, 1]))
        let offset = (rows - 1) * dim
        lastRow.withMutableSpan(of: Float.self) { dst in
            for i in 0 ..< dim { dst[i] = all[offset + i] }
        }
        let logits = try projectAfterForward(
            try lastRow.view(named: "last_normalised"), cache: cache, scratch: scratch)
        return try logits.toFloat32Array()
    }

    /// Runs a forward pass returning BOTH full-position logits AND the target-layer input hidden states
    /// (`t_layer_inp[layer]` BEFORE logical `layer` runs, matching llama.cpp / DFlash2 exact semantics).
    public func forwardWithLayerInputs(
        tokens: [Int], positions: [Int], cache: any DecoderCache,
        captureLayerInputs: [Int], scratch: ScratchArena? = nil
    ) throws(EngineError) -> (logits: MutableTensor, layerInputs: [Int: MutableTensor]) {
        let (normalised, captured) = try normalisedStatesWithLayerInputs(
            tokens: tokens, positions: positions, cache: cache,
            captureLayerInputs: captureLayerInputs, scratch: scratch)
        let logits = try projectAfterForward(
            try normalised.view(named: "normalised"), cache: cache, scratch: scratch)
        return (logits, captured)
    }

    func normalisedStates(
        tokens: [Int], positions: [Int], cache: any DecoderCache, scratch: ScratchArena?,
        captureLayerInputs: [Int], captured: inout [Int: MutableTensor]
    ) throws(EngineError) -> MutableTensor {
        guard tokens.count == positions.count, !tokens.isEmpty else {
            throw EngineError.shapeMismatch(
                expected: [positions.count], actual: [tokens.count])
        }
        try cacheRequirements.validate(cache, tokenCount: tokens.count)
        let recurrent = try cacheRequirements.hostRecurrentState(in: cache)
        var hidden = try embed(tokens, scratch: scratch)
        let captureSet = Set(captureLayerInputs)
        let perLayerInputs: [MutableTensor]? =
            if let ple = support.perLayerEmbedding {
                try PerLayerEmbeddings.compute(
                    tokens: tokens, hidden: try hidden.view(named: "hidden"),
                    config: ple, weights: weights, dispatcher: dispatcher)
            } else {
                nil
            }
        do throws(EngineError) {
            for (idx, layer) in layers.enumerated() {
                if captureSet.contains(idx) {
                    captured[idx] = hidden
                }
                let pleView: TensorView? =
                    if let perLayerInputs, idx < perLayerInputs.count {
                        try perLayerInputs[idx].view(named: "ple.\(idx)")
                    } else {
                        nil
                    }
                let next = try layer.forward(
                    hidden: try hidden.view(named: "hidden"), positions: positions, cache: cache,
                    scratch: scratch, perLayerInput: pleView)
                if !captureSet.contains(idx) {
                    scratch?.give(hidden)
                }
                if architecture.appliesLoopBoundaryNorm(afterLogicalLayer: idx) {
                    let normed = try normalise(try next.view(named: "loop_norm"), scratch: scratch)
                    scratch?.give(next)
                    hidden = normed
                } else {
                    hidden = next
                }
            }
            // Once per sequence, after every block has folded these tokens into its state.
            recurrent?.advance(by: tokens.count)
            let normalised = try normalise(try hidden.view(named: "hidden"), scratch: scratch)
            scratch?.give(hidden)
            return normalised
        } catch {
            cache.invalidateAfterFailure()
            throw error
        }
    }

    func embed(
        _ tokens: [Int], scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        let width = architecture.embeddingDimension
        let table = try weights.view(of: embeddingName)
        let shape = try TensorShape([width, tokens.count])
        var hidden =
            scratch?.take(dataType: .float32, shape: shape)
            ?? MutableTensor(dataType: .float32, shape: shape)
        var row = MutableTensor(dataType: .float32, shape: try TensorShape([width]))
        for (index, token) in tokens.enumerated() {
            guard token >= 0, token < architecture.vocabularySize else {
                throw EngineError.shapeMismatch(
                    expected: [architecture.vocabularySize], actual: [token])
            }
            try Self.gather(
                token: token, from: table, scale: support.embeddingScale,
                index: index, into: &hidden, row: &row)
        }
        return hidden
    }

    func normalise(
        _ input: TensorView, scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        let request = try NormalisationRequest(
            input: input, gain: try weights.view(of: outputNormName),
            epsilon: architecture.normEpsilon)
        var output =
            scratch?.take(dataType: .float32, shape: input.shape)
            ?? MutableTensor(dataType: .float32, shape: input.shape)
        try dispatcher.backend(for: request.descriptor).rmsNorm(request, into: &output)
        return output
    }

    public func project(
        _ input: TensorView, scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        let request = try MatrixMultiplyRequest(
            input: input, weights: try weights.view(of: outputName))
        var output =
            scratch?.take(dataType: .float32, shape: request.outputShape)
            ?? MutableTensor(dataType: .float32, shape: request.outputShape)
        try dispatcher.backend(for: request.descriptor).matrixMultiply(request, into: &output)
        softcap(&output)
        return output
    }

    /// Host-side logit post-processing (`logit_scale` then `final_logit_softcapping`), shared across all backends.
    private func softcap(_ logits: inout MutableTensor) {
        guard support.logitScale != 1 || (support.finalLogitSoftcap ?? 0) != 0 else { return }
        logits.withMutableSpan(of: Float.self) { values in
            support.postprocessLogits(&values)
        }
    }
}
