/// One transformer block, executed through the dispatcher and over a cache. Keys are rotated *before* they're cached, not read out and rotated per query — that's what lets a rolling window drop the oldest positions without invalidating the rotation of the ones that remain. Terms beyond what `LayerTensorNames` finds tensors for are refused at construction by `ArchitectureSupport`, since a silently-dropped term produces fluent output with no test downstream to catch it.
public struct TransformerLayer: Sendable {
    // `dispatcher`/`architecture` aren't `private` because `TransformerLayer+Attention.swift` needs them and Swift's `private` doesn't cross files; only projection-only state stays private.
    let dispatcher: BackendDispatcher
    let architecture: ArchitectureMetadata
    let names: LayerTensorNames
    let weights: ModelWeights
    let expertBank: TieredExpertBank?

    /// The recurrence of a linear-attention block; `nil` for a block that attends.
    let linearAttention: GatedDeltaNet?

    /// Per-block, not per-model — Gemma 3/4 give local blocks a base of 10 000 and global blocks 1 000 000, so this can't be hoisted to a shared constant.
    let inverseFrequencies: [Float]

    /// The base `inverseFrequencies` was derived from — kept alongside it so a request states one rotation, not a table from one base and a fallback from another.
    private let ropeTheta: Float

    /// YaRN's attention temperature; 1 for every other scaling scheme.
    let attentionScale: Float

    let attentionSoftcap: Float?

    /// The attention geometry of this block (`nil` for recurrent blocks).
    let layerGeometry: AttentionLayerGeometry?

    /// Local sliding-window width for this block (`nil` when global / full-context).
    let localSlidingWindow: Int?

    /// Whether `attention_k_eq_v` ties `V := K_pre_rope` when `v_proj` is absent on this layer!
    let tiesKeyAndValue: Bool

    /// Whether this layer owns its KV cache slot (false when sharing an earlier layer's KV, e.g. Gemma 4).
    let ownsKV: Bool

    /// Gemma 4 attention: gain-free V RMSNorm and `scale = 1.0` (omits `1/sqrt(d)`).
    let usesGemma4Attention: Bool

    /// Cached scalar from `blk.N.layer_output_scale.weight`, or `nil` when absent.
    let layerOutputScalar: Float?

    /// Which block this is, counting every block.
    let index: Int

    /// The slice of the key/value cache this block reads (and writes when `ownsKV` is true).
    let cacheLayer: Int

    /// The slot of the recurrent state this block owns, for a linear-attention block.
    let recurrentSlot: Int?

    /// `support` defaults to resolving fresh (refused the same way a whole model would be) — pass the shared instance from `LanguageModel` so a thirty-block model resolves it once, not per block.
    public init(
        layer index: Int, of weights: ModelWeights, dispatcher: BackendDispatcher,
        support: ArchitectureSupport? = nil, expertBank: TieredExpertBank? = nil
    ) throws(EngineError) {
        let resolved: ArchitectureSupport
        if let support {
            resolved = support
        } else {
            resolved = try ArchitectureSupport(of: weights)
        }
        self.dispatcher = dispatcher
        self.architecture = weights.architecture
        let physicalIndex = weights.architecture.physicalLayer(forLogical: index)
        self.names = try LayerTensorNames(layer: physicalIndex, in: weights)
        self.weights = weights
        self.expertBank = expertBank
        // Extra post-trunk draft-head blocks (e.g. Qwen3.5 `blk.32.nextn.*` where `index == layerCount`)
        // inherit uniform attention geometry rather than indexing past `layerCount`.
        let geom: AttentionLayerGeometry? =
            index < weights.architecture.layerCount
            ? try weights.architecture.attentionGeometry(atLayer: index) : nil
        self.layerGeometry = geom
        self.localSlidingWindow = resolved.localWindow(ofLayer: index)
        self.ownsKV = resolved.ownsKV(atLayer: index)
        self.usesGemma4Attention = resolved.usesGemma4Attention
        self.tiesKeyAndValue = ownsKV && !weights.contains(names.value) && weights.contains(names.key)
        if let scaleName = names.layerOutputScale {
            let vals = try weights.view(of: scaleName).materialisedFloat32()
            self.layerOutputScalar = vals.first
        } else {
            self.layerOutputScalar = nil
        }
        let rotDim = geom?.ropeDimension ?? weights.architecture.ropeDimension
        let layerBase = resolved.rotary.base(ofLayer: index)
        if rotDim != weights.architecture.ropeDimension {
            self.inverseFrequencies = resolved.scaling.inverseFrequencies(
                headDimension: rotDim, theta: layerBase)
        } else {
            self.inverseFrequencies = resolved.rotary.table(ofLayer: index)
        }
        self.ropeTheta = layerBase
        self.attentionScale = resolved.attentionScale
        self.attentionSoftcap = resolved.attentionLogitSoftcap
        self.index = index
        self.cacheLayer = resolved.kvCacheSlot(ofLayer: index, architecture: weights.architecture)
        self.recurrentSlot = weights.architecture.recurrentSlot(ofLayer: index)
        self.linearAttention = try Self.linearAttention(
            of: names, layer: index, in: weights)
    }

    /// A block's own tensors decide what it is, and the header's layer flags must agree with them: a flag that
    /// says "attends" over a block that ships a convolution would run the wrong half of the model.
    private static func linearAttention(
        of names: LayerTensorNames, layer: Int, in weights: ModelWeights
    ) throws(EngineError) -> GatedDeltaNet? {
        let architecture = weights.architecture
        guard let linear = names.linearAttention else {
            guard !architecture.isLinearAttention(layer: layer) else {
                throw EngineError.missingTensor(name: "blk.\(layer).attn_qkv.weight")
            }
            return nil
        }
        guard let hybrid = architecture.hybrid, architecture.isLinearAttention(layer: layer) else {
            throw EngineError.unsupportedArchitecture(
                feature: "linear-attention block the header does not declare",
                detail:
                    "block \(layer) ships \(linear.qkv), but the metadata does not mark it "
                    + "recurrent, so its geometry is unknown")
        }
        guard names.attentionNorm != nil else {
            throw EngineError.missingTensor(name: "the pre-attention gain of block \(layer)")
        }
        return try GatedDeltaNet(
            names: linear, geometry: hybrid.linearAttention, epsilon: architecture.normEpsilon,
            weights: weights)
    }

    /// `hidden` is `positions.count` rows of `embeddingDimension`, fp32; a `cache` shaped for another model is refused rather than written into.
    /// When `isBidirectional` is `true` (encoder embedding models such as ModernBERT, Nomic, BGE), every query position attends to all `length` keys in `cache`.
    public func forward(
        hidden: TensorView, positions: [Int], cache: any DecoderCache,
        scratch: ScratchArena? = nil, isBidirectional: Bool = false,
        perLayerInput: TensorView? = nil
    ) throws(EngineError) -> MutableTensor {
        let attention: (output: MutableTensor, normalised: MutableTensor?)
        if linearAttention != nil {
            attention = try linearAttentionHalf(hidden: hidden, cache: cache, scratch: scratch)
        } else {
            try requireCompatible(cache)
            attention = try attentionHalf(
                hidden: hidden, positions: positions, cache: cache, scratch: scratch,
                isBidirectional: isBidirectional)
        }
        var output = try feedForwardHalf(afterAttention: attention.output, scratch: scratch)
        if let perLayerInput, let gateName = names.perLayerInputGate,
            let projName = names.perLayerProjection
        {
            output = try applyPerLayerEmbedding(
                output, perLayerInput: perLayerInput, gateName: gateName,
                projName: projName, postNormName: names.perLayerPostNorm, scratch: scratch)
        }
        if let scalar = layerOutputScalar {
            output.withMutableSpan(of: Float.self) { dst in
                for i in 0 ..< dst.count { dst[i] *= scalar }
            }
        }
        // Given last, as it always was, so the arena hands buffers back in the same order.
        if let normalised = attention.normalised { scratch?.give(normalised) }
        return output
    }
}

extension TransformerLayer {
    func requireCompatible(_ cache: any DecoderCache) throws(EngineError) {
        let keyValueHeads = layerGeometry?.keyValueHeadCount ?? architecture.keyValueHeadCount
        let keyDim = layerGeometry?.keyDimension ?? architecture.headDimension
        let valDim = layerGeometry?.valueDimension ?? architecture.headDimension
        guard let cache = cache as? any KeyValueCache else {
            try DecoderCacheRequirements.validateLayer(
                cache, slot: cacheLayer, slots: architecture.attentionLayerCount(),
                expected: (keyValueHeads, keyDim, valDim))
            return
        }
        guard cache.shape.layerCount > cacheLayer,
            cache.shape.keyValueHeadCount == keyValueHeads,
            cache.shape.headDimension >= keyDim, keyDim == valDim
        else {
            throw EngineError.shapeMismatch(
                expected: [architecture.attentionLayerCount(), keyValueHeads, keyDim],
                actual: [
                    cache.shape.layerCount, cache.shape.keyValueHeadCount,
                    cache.shape.headDimension
                ])
        }
    }

    /// The attention sub-block and its residual add. `normalised` is the pre-norm buffer, returned for the
    /// caller to give back once the whole block is done.
    func attentionHalf(
        hidden: TensorView, positions: [Int], cache: any DecoderCache, scratch: ScratchArena?,
        isBidirectional: Bool = false
    ) throws(EngineError) -> (output: MutableTensor, normalised: MutableTensor?) {
        let heads = layerGeometry?.headCount ?? architecture.headCount
        let keyValueHeads = layerGeometry?.keyValueHeadCount ?? architecture.keyValueHeadCount
        let keyDimension = layerGeometry?.keyDimension ?? architecture.headDimension
        let valueDimension = layerGeometry?.valueDimension ?? architecture.headDimension
        let tokens = positions.count
        var normalised: MutableTensor?
        if let gain = names.attentionNorm {
            normalised = try normalise(hidden, gain: gain, scratch: scratch)
        }
        let normalisedView = try normalised?.view() ?? hidden
        var projectedQueries = try project(
            normalisedView, by: names.query, bias: names.queryBias, scratch: scratch)
        var outputGate: MutableTensor?
        if architecture.attentionOutputGate {
            let split = try splitGatedQueries(projectedQueries, tokens: tokens, scratch: scratch)
            projectedQueries = split.queries
            outputGate = split.gate
        }
        let normalisedQueries = try normalisePerHead(
            projectedQueries, gain: names.queryNorm, heads: heads, headDimension: keyDimension,
            tokens: tokens, scratch: scratch)
        let queries = try rotate(
            normalisedQueries, positions: positions, heads: heads, dim: keyDimension,
            scratch: scratch)

        if ownsKV {
            let projectedKeys = try project(
                normalisedView, by: names.key, bias: names.keyBias, scratch: scratch)
            var values: MutableTensor
            if tiesKeyAndValue {
                values = MutableTensor(dataType: projectedKeys.dataType, shape: projectedKeys.shape)
                let kArr = try projectedKeys.toFloat32Array()
                values.withMutableSpan(of: Float.self) { dst in
                    for i in 0 ..< kArr.count { dst[i] = kArr[i] }
                }
            } else {
                values = try project(
                    normalisedView, by: names.value, bias: names.valueBias, scratch: scratch)
            }
            let normalisedKeys = try normalisePerHead(
                projectedKeys, gain: names.keyNorm, heads: keyValueHeads,
                headDimension: keyDimension, tokens: tokens, scratch: scratch)
            if usesGemma4Attention {
                values = try normalisePerHeadGainFree(
                    values, heads: keyValueHeads, headDimension: valueDimension, tokens: tokens,
                    scratch: scratch)
            }
            let keys = try rotate(
                normalisedKeys, positions: positions, heads: keyValueHeads, dim: keyDimension,
                scratch: scratch)
            try cache.append(
                keys: try keys.view(named: "keys"), values: try values.view(named: "values"),
                layer: cacheLayer, tokenCount: tokens)
            scratch?.give(keys)
            scratch?.give(values)
        }

        var attended = try attend(
            queries: queries, cache: cache, tokens: tokens,
            geometry: (heads: heads, keyDim: keyDimension, valueDim: valueDimension),
            scratch: scratch, isBidirectional: isBidirectional)
        scratch?.give(queries)
        if let outputGate {
            applyOutputGate(outputGate, to: &attended)
            scratch?.give(outputGate)
        }
        let projected = try project(
            try attended.view(), by: names.attentionOutput, bias: names.attentionOutputBias,
            scratch: scratch)
        scratch?.give(attended)
        // `add` writes into (and returns) its right-hand operand — the residual now lives in that buffer, which must not also be `scratch?.give`n.
        let afterAttention = try add(
            hidden,
            try postNormalise(projected, gain: names.attentionPostNorm, scratch: scratch))
        return (afterAttention, normalised)
    }

    /// The feed-forward sub-block and its residual add; gives `afterAttention` back once it is summed.
    func feedForwardHalf(
        afterAttention: MutableTensor, scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        var normalisedAgain: MutableTensor?
        if let gain = names.feedForwardNorm {
            normalisedAgain = try normalise(
                try afterAttention.view(), gain: gain, scratch: scratch)
        }
        // Spelled as a branch, not `??`: a throwing right-hand side widens the
        // typed throw to `any Error`.
        let againView: TensorView
        if let normalisedAgain {
            againView = try normalisedAgain.view()
        } else {
            againView = try afterAttention.view()
        }
        if let moe = names.moe {
            guard let topK = architecture.sparsity?.activeExpertCount, topK >= 1 else {
                throw EngineError.unsupportedArchitecture(
                    feature: "mixture-of-experts routing",
                    detail: "block \(index) carries MoE tensors without an activeExpertCount")
            }
            let down: MutableTensor
            if let expertBank {
                let tiered = try moe.buildTieredWeights(from: weights, layerIndex: index, expertBank: expertBank)
                down = try QwenMoEFeedForward.forward(
                    input: againView, weights: tiered, topK: topK,
                    activation: architecture.activation, dispatcher: dispatcher)
            } else {
                let moeWeights = try moe.buildWeights(from: weights)
                down = try QwenMoEFeedForward.forward(
                    input: againView, weights: moeWeights, topK: topK,
                    activation: architecture.activation, dispatcher: dispatcher)
            }
            if let normalisedAgain { scratch?.give(normalisedAgain) }
            let output = try add(
                try afterAttention.view(),
                try postNormalise(down, gain: names.feedForwardPostNorm, scratch: scratch))
            scratch?.give(afterAttention)
            return output
        }
        // Gate's bias is added by the projection, before the activation — `silu(Wx + b)` and `silu(Wx) + b` have the same shape and magnitude and are different models.
        let gate = try project(againView, by: names.gate, bias: names.gateBias, scratch: scratch)
        let up = try project(againView, by: names.up, bias: names.upBias, scratch: scratch)
        if let normalisedAgain { scratch?.give(normalisedAgain) }

        let activationRequest = try ActivationRequest(
            input: try up.view(), gate: try gate.view(), kind: architecture.activation)
        var activated =
            scratch?.take(dataType: .float32, shape: up.shape)
            ?? MutableTensor(dataType: .float32, shape: up.shape)
        try dispatcher.backend(for: activationRequest.descriptor)
            .activation(activationRequest, into: &activated)
        scratch?.give(gate)
        scratch?.give(up)

        let down = try project(
            try activated.view(), by: names.down, bias: names.downBias, scratch: scratch)
        scratch?.give(activated)
        let output = try add(
            try afterAttention.view(),
            try postNormalise(down, gain: names.feedForwardPostNorm, scratch: scratch))
        scratch?.give(afterAttention)
        return output
    }

    func normalise(
        _ input: TensorView, gain name: String, scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        let request = try NormalisationRequest(
            input: input, gain: try weights.view(of: name), epsilon: architecture.normEpsilon)
        var output =
            scratch?.take(dataType: .float32, shape: input.shape)
            ?? MutableTensor(dataType: .float32, shape: input.shape)
        try dispatcher.backend(for: request.descriptor).rmsNorm(request, into: &output)
        return output
    }

    /// Normalises a projected query or key, over the width its own gain names.
    ///
    /// **Two widths are in the wild and the gain is what distinguishes them.**
    /// Qwen3 and Gemma 3 normalise per head, so the gain is `headDimension`
    /// long and this reinterprets as `[headDimension, heads · tokens]` — a
    /// retain, not a copy. OLMo 2 normalises the whole projection in one go,
    /// so its gain is `heads · headDimension` long and the row is left as it
    /// is. The two produce `heads` scales and one scale respectively; picking
    /// wrongly does not fail loudly, because only a single-head model's shapes
    /// collide, so the width is read off the tensor rather than assumed from
    /// the family.
    private func normalisePerHead(
        _ input: consuming MutableTensor, gain name: String?, heads: Int, headDimension: Int,
        tokens: Int, scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        guard let name else { return input }
        let width = heads * headDimension
        let elements = try weights.view(of: name).shape.elementCount
        let perRow: Int
        switch elements {
            case headDimension: perRow = headDimension
            case width: perRow = width
            default:
                throw EngineError.shapeMismatch(expected: [headDimension, width], actual: [elements])
        }
        let shape = input.shape
        let perHead = try TensorShape([perRow, (width / perRow) * tokens])
        let reinterpreted = try MutableTensor(
            dataType: input.dataType, shape: perHead, bytes: input.bytes)
        let request = try NormalisationRequest(
            input: try reinterpreted.view(named: name), gain: try weights.view(of: name),
            epsilon: architecture.normEpsilon)
        var output =
            scratch?.take(dataType: .float32, shape: perHead)
            ?? MutableTensor(dataType: .float32, shape: perHead)
        try dispatcher.backend(for: request.descriptor).rmsNorm(request, into: &output)
        scratch?.give(input)
        return try MutableTensor(dataType: .float32, shape: shape, bytes: output.bytes)
    }

    /// Placement is exact: `x + norm_post(f(norm_pre(x)))`, not `norm_post(x + f(...))` or `x + f(...)` — all three are finite and produce fluent text, but only one matches the trained model.
    private func postNormalise(
        _ input: consuming MutableTensor, gain name: String?, scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        guard let name else { return input }
        let normalised = try normalise(
            try input.view(named: "sub-block output"), gain: name, scratch: scratch)
        scratch?.give(input)
        return normalised
    }

    func project(
        _ input: TensorView, by name: String, bias biasName: String? = nil,
        scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        // `Optional.map` can't carry a typed throw, so this is a plain branch rather than `.map` for one optional.
        var bias: TensorView?
        if let biasName { bias = try weights.view(of: biasName) }
        let request = try MatrixMultiplyRequest(
            input: input, weights: try weights.view(of: name), bias: bias)
        var output =
            scratch?.take(dataType: .float32, shape: request.outputShape)
            ?? MutableTensor(dataType: .float32, shape: request.outputShape)
        try dispatcher.backend(for: request.descriptor).matrixMultiply(request, into: &output)
        return output
    }

    private func rotate(
        _ input: consuming MutableTensor, positions: [Int], heads: Int, dim: Int,
        scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        let rotDim = layerGeometry?.ropeDimension ?? architecture.ropeDimension
        if rotDim < dim {
            return try rotatePartially(
                input, positions: positions, heads: heads, headDimension: dim,
                rotaryDimension: rotDim, scratch: scratch)
        }
        let shape = input.shape
        let request = try RotaryRequest(
            input: try input.view(), headDimension: dim, headCount: heads,
            positions: positions, theta: ropeTheta,
            pairing: architecture.ropePairing, inverseFrequencies: inverseFrequencies)
        var output =
            scratch?.take(dataType: .float32, shape: shape)
            ?? MutableTensor(dataType: .float32, shape: shape)
        try dispatcher.backend(for: request.descriptor).rotaryEmbedding(request, into: &output)
        scratch?.give(input)
        return output
    }

    func add(
        _ lhs: TensorView, _ rhs: consuming MutableTensor
    ) throws(EngineError) -> MutableTensor {
        let left = try lhs.materialisedFloat32()
        var output = rhs
        output.withMutableSpan(of: Float.self) { destination in
            for index in 0 ..< destination.count { destination[index] += left[index] }
        }
        return output
    }
}

extension TensorView {
    public func materialisedFloat32() throws(EngineError) -> [Float] {
        var buffer = MutableTensor(dataType: .float32, shape: shape)
        try BlockDequantiser.dequantise(self, into: &buffer)
        return try buffer.toFloat32Array()
    }
}
