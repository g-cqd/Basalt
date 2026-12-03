/// One transformer block, written out as `GraphNode`s instead of executed: a decode step's 211 kernel calls measured 25.9 ms of submission latency against a ~1.55 ms weights roof, cut to 0.47 ms encoded into one command buffer. Deliberately not a second implementation — every term is `TransformerLayer`'s, same order, same `LayerTensorNames` — so a checkpoint whose terms this can't express is refused rather than approximated.
struct TransformerBlockLowering {
    /// Which block this is — determines the slice of the cache its attention owns.
    let index: Int

    let names: LayerTensorNames
    let architecture: ArchitectureMetadata

    let attentionScale: Float

    /// Carried only to be *refused* — `GraphAttributes` has no slot for it beside `scale`, and a cap silently ignored by this path while applied by the per-operation one would make the two disagree about what the checkpoint means, both while producing fluent text.
    let attentionSoftcap: Float?

    var isBidirectional: Bool = false

    func emit(
        into builder: inout DecodeGraphBuilder, reading input: String,
        rotary: DecodeGraphBuilder.RotaryTables, of weights: ModelWeights
    ) throws(EngineError) -> String {
        if let cap = attentionSoftcap {
            throw EngineError.unsupportedArchitecture(
                feature: "attention logit softcapping in a compiled region",
                detail:
                    "the checkpoint squashes every attention score through `\(cap) · tanh(x / "
                    + "\(cap))` before the softmax, and GraphOperation.attention has no attribute "
                    + "for it. This block runs through the per-operation path instead, where "
                    + "SoftmaxRequest.softcap carries the term")
        }
        let afterAttention =
            architecture.isLinearAttention(layer: index)
            ? try emitLinearAttention(into: &builder, reading: input, of: weights)
            : try emitAttention(into: &builder, reading: input, rotary: rotary, of: weights)
        return try emitFeedForward(into: &builder, reading: afterAttention, of: weights)
    }

    func local(_ suffix: String) -> String { "blk\(index).\(suffix)" }

    /// The attention sub-block and its residual add.
    private func emitAttention(
        into builder: inout DecodeGraphBuilder, reading input: String,
        rotary: DecodeGraphBuilder.RotaryTables, of weights: ModelWeights
    ) throws(EngineError) -> String {
        let width = architecture.embeddingDimension
        let heads = architecture.headCount
        let keyValueHeads = architecture.keyValueHeadCount
        let headDimension = architecture.headDimension
        let queryWidth = heads * headDimension
        let keyWidth = keyValueHeads * headDimension
        let tokens = builder.tokenCount

        // A pre-norm-absent block emits no node at all and the sub-block reads
        // the residual stream directly, which is what OLMo 2 was trained as.
        var normalised = input
        if let gain = names.attentionNorm {
            normalised = try builder.emit(
                .rmsNorm, [input, builder.constant(try weights.view(of: gain))],
                named: local("attn_norm"), shape: [width, tokens],
                attributes: GraphAttributes(epsilon: architecture.normEpsilon))
        }

        let (queries, outputGate) = try emitQueries(
            into: &builder, reading: normalised, of: weights)
        let keys = try project(
            &builder, normalised, by: (names.key, names.keyBias), named: local("k"),
            width: keyWidth, of: weights)
        let values = try project(
            &builder, normalised, by: (names.value, names.valueBias), named: local("v"),
            width: keyWidth, of: weights)

        // Reshaped to `[headDimension, heads · tokens]` because the norm reduces over one *head*, not one token — the same reinterpretation `TransformerLayer` does via a reinterpreting `MutableTensor`; must match, or the two implementations diverge.
        let normalisedQueries = try normalisePerHead(
            &builder, queries, gain: names.queryNorm, heads: heads, named: local("q_norm"),
            of: weights)
        let normalisedKeys = try normalisePerHead(
            &builder, keys, gain: names.keyNorm, heads: keyValueHeads, named: local("k_norm"),
            of: weights)

        let rotation = try rotation()
        let rotatedQueries = try builder.emit(
            .rope, [normalisedQueries, rotary.queryCosine, rotary.querySine],
            named: local("qr"), shape: [queryWidth, tokens], attributes: rotation)
        let rotatedKeys = try builder.emit(
            .rope, [normalisedKeys, rotary.keyCosine, rotary.keySine],
            named: local("kr"), shape: [keyWidth, tokens], attributes: rotation)

        // A hybrid model's cache holds only the blocks that attend, so a block addresses its slot among them.
        let attended = try gated(
            try builder.emit(
                .attention, [rotatedQueries, rotatedKeys, values],
                named: local("attended"), shape: [queryWidth, tokens],
                attributes: GraphAttributes(
                    scale: attentionScale / Float(headDimension).squareRoot(),
                    headDimension: headDimension, headCount: heads,
                    keyValueHeadCount: keyValueHeads,
                    layerIndex: architecture.attentionSlot(ofLayer: index) ?? index,
                    isBidirectional: isBidirectional ? true : nil)),
            by: outputGate, into: &builder)

        let projected = try project(
            &builder, attended, by: (names.attentionOutput, names.attentionOutputBias),
            named: local("attn_out"), width: width, of: weights)
        return try builder.emit(
            .add,
            [
                input,
                try postNormalise(
                    &builder, projected, gain: names.attentionPostNorm, named: local("attn_post"),
                    of: weights)
            ],
            named: local("residual"), shape: [width, tokens])
    }

    /// The feed-forward sub-block and its residual add.
    func emitFeedForward(
        into builder: inout DecodeGraphBuilder, reading afterAttention: String,
        of weights: ModelWeights
    ) throws(EngineError) -> String {
        if names.moe != nil {
            throw EngineError.unsupportedArchitecture(
                feature: "mixture-of-experts routing in a compiled region",
                detail:
                    "block \(index) routes dynamically per token across sparse experts; "
                    + "it runs through the per-operation QwenMoEFeedForward path")
        }
        let width = architecture.embeddingDimension
        let tokens = builder.tokenCount
        var normalisedAgain = afterAttention
        if let gain = names.feedForwardNorm {
            normalisedAgain = try builder.emit(
                .rmsNorm, [afterAttention, builder.constant(try weights.view(of: gain))],
                named: local("ffn_norm"), shape: [width, tokens],
                attributes: GraphAttributes(epsilon: architecture.normEpsilon))
        }
        let feedForward = architecture.feedForwardDimension
        // Gate's bias is added by the projection, before the activation — `silu(Wx + b)` and `silu(Wx) + b` have the same shape and magnitude and are different models.
        let gate = try project(
            &builder, normalisedAgain, by: (names.gate, names.gateBias), named: local("gate"),
            width: feedForward, of: weights)
        let up = try project(
            &builder, normalisedAgain, by: (names.up, names.upBias), named: local("up"),
            width: feedForward, of: weights)
        let gated = try emitGate(
            &builder, activating: gate, by: try Self.activation(architecture.activation),
            times: up, named: ("activated", "gated"), width: feedForward)
        let down = try project(
            &builder, gated, by: (names.down, names.downBias), named: local("down"), width: width,
            of: weights)
        return try builder.emit(
            .add,
            [
                afterAttention,
                try postNormalise(
                    &builder, down, gain: names.feedForwardPostNorm, named: local("ffn_post"),
                    of: weights)
            ],
            named: local("out"), shape: [width, tokens])
    }

    /// `activation(gate) · other`: the activation immediately before its multiply, which is the shape the backend folds
    /// into one launch. A feed-forward, a delta-net block's output gate and an attention block's all take it.
    func emitGate(
        _ builder: inout DecodeGraphBuilder, activating gate: String,
        by activation: GraphOperation, times other: String, named names: (String, String),
        width: Int
    ) throws(EngineError) -> String {
        let tokens = builder.tokenCount
        let activated = try builder.emit(
            activation, [gate], named: local(names.0), shape: [width, tokens])
        return try builder.emit(
            .multiply, [activated, other], named: local(names.1), shape: [width, tokens])
    }

    /// `geluTanh` has no `GraphOperation` case and differs from the exact form by up to 0.003 absolute — small until it's the difference between two token logits, so it's refused here rather than substituted; the per-operation path computes it exactly.
    static func activation(_ kind: ActivationFunction) throws(EngineError) -> GraphOperation {
        switch kind {
            case .silu: .silu
            case .gelu: .gelu
            case .geluTanh:
                throw EngineError.unsupportedArchitecture(
                    feature: "a tanh-approximated GeLU in a compiled region",
                    detail:
                        "GraphOperation spells the exact error-function form only, and the two differ "
                        + "by up to 0.003 absolute. This block runs through the per-operation path "
                        + "instead, where the approximation is computed exactly as trained")
        }
    }

    /// Bias is a separate `.add`, not a third matmul operand (that would be a new contract for every backend) — it declares `GraphAttributes.rowLength` so "one bias row per position" is a stated node property at any width, not an accident of shape.
    func project(
        _ builder: inout DecodeGraphBuilder, _ input: String,
        by projection: (weight: String, bias: String?), named output: String, width: Int,
        of weights: ModelWeights
    ) throws(EngineError) -> String {
        let (name, biasName) = projection
        let tokens = builder.tokenCount
        let product = try builder.emit(
            .matmul, [input, builder.constant(try weights.view(of: name))],
            named: output, shape: [width, tokens],
            attributes: GraphAttributes(transposeRight: true))
        guard let biasName else { return product }
        return try builder.emit(
            .add, [product, builder.constant(try weights.view(of: biasName))],
            named: "\(output)_biased", shape: [width, tokens],
            attributes: GraphAttributes(rowLength: width))
    }

    /// The width is read off the gain, exactly as `TransformerLayer` reads it:
    /// a `headDimension`-long gain normalises per head (Qwen3, Gemma 3), a
    /// `heads · headDimension`-long one normalises the whole projection
    /// (OLMo 2). The two must agree with the host path or the compiled region
    /// and the oracle compute different models.
    func normalisePerHead(
        _ builder: inout DecodeGraphBuilder, _ input: String, gain name: String?, heads: Int,
        named output: String, of weights: ModelWeights
    ) throws(EngineError) -> String {
        guard let name else { return input }
        let headDimension = architecture.headDimension
        let tokens = builder.tokenCount
        let gain = try weights.view(of: name)
        let width = heads * headDimension
        let elements = gain.shape.elementCount
        let perRow: Int
        switch elements {
            case headDimension: perRow = headDimension
            case width: perRow = width
            default:
                throw EngineError.shapeMismatch(expected: [headDimension, width], actual: [elements])
        }
        return try builder.emit(
            .rmsNorm, [input, builder.constant(gain)],
            named: output, shape: [perRow, (width / perRow) * tokens],
            attributes: GraphAttributes(epsilon: architecture.normEpsilon))
    }

    func postNormalise(
        _ builder: inout DecodeGraphBuilder, _ input: String, gain name: String?,
        named output: String, of weights: ModelWeights
    ) throws(EngineError) -> String {
        guard let name else { return input }
        let width = architecture.embeddingDimension
        let tokens = builder.tokenCount
        return try builder.emit(
            .rmsNorm, [input, builder.constant(try weights.view(of: name))],
            named: output, shape: [width, tokens],
            attributes: GraphAttributes(epsilon: architecture.normEpsilon))
    }
}
