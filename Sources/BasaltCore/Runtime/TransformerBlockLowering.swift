/// Lowers one transformer block — standard attention or Gated DeltaNet, then feed-forward — into `DecodeGraphBuilder`.
struct TransformerBlockLowering {
    let index: Int
    let names: LayerTensorNames
    let architecture: ArchitectureMetadata
    let attentionScale: Float
    let attentionSoftcap: Float?
    var isBidirectional: Bool = false
    var layerGeometry: AttentionLayerGeometry? = nil
    var slidingWindow: Int? = nil
    var ownsKV: Bool = true
    var cacheLayer: Int? = nil
    var usesGemma4Attention: Bool = false
    var perLayerInputName: String? = nil
    var flashDecodeSplits: Int? = nil
    var kvCacheIsQuantised: Bool = false
    var kvCacheIsTurboQuant: Bool = false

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
        var output = try emitFeedForward(into: &builder, reading: afterAttention, of: weights)
        if let pleInput = perLayerInputName, let gateName = names.perLayerInputGate,
            let projName = names.perLayerProjection
        {
            output = try emitPerLayerEmbedding(
                into: &builder, reading: output, perLayerInput: pleInput,
                tensors: (gateName, projName, names.perLayerPostNorm), of: weights)
        }
        if let scaleName = names.layerOutputScale {
            let width = architecture.embeddingDimension
            let tokens = builder.tokenCount
            output = try builder.emit(
                .multiply, [output, builder.constant(try weights.view(of: scaleName))],
                named: local("layer_scaled"), shape: [width, tokens],
                attributes: GraphAttributes(rowLength: 1))
        }
        return output
    }

    func local(_ suffix: String) -> String { "blk\(index).\(suffix)" }

    /// The attention sub-block and its residual add.
    private func emitAttention(
        into builder: inout DecodeGraphBuilder, reading input: String,
        rotary: DecodeGraphBuilder.RotaryTables, of weights: ModelWeights
    ) throws(EngineError) -> String {
        let width = architecture.embeddingDimension
        let heads = layerGeometry?.headCount ?? architecture.headCount
        let keyValueHeads = layerGeometry?.keyValueHeadCount ?? architecture.keyValueHeadCount
        let headDimension = layerGeometry?.keyDimension ?? architecture.headDimension
        let queryWidth = heads * headDimension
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
            into: &builder, reading: normalised, heads: heads, headDimension: headDimension,
            of: weights)
        let normalisedQueries = try normalisePerHead(
            &builder, queries, gain: names.queryNorm,
            shape: (heads, headDimension), named: local("q_norm"), of: weights)

        let rotation = try rotation(headDimension: headDimension)
        let rotatedQueries = try builder.emit(
            .rope, [normalisedQueries, rotary.queryCosine, rotary.querySine],
            named: local("qr"), shape: [queryWidth, tokens], attributes: rotation)

        let attnInputs = try emitKeyValueInputs(
            into: &builder, reading: (normalised, rotatedQueries),
            geometry: (keyValueHeads, headDimension), rotary: (rotary, rotation), of: weights)

        let scale =
            usesGemma4Attention
            ? attentionScale : (attentionScale / Float(headDimension).squareRoot())
        let slot = cacheLayer ?? architecture.attentionSlot(ofLayer: index) ?? index
        let attended = try gated(
            try builder.emit(
                .attention, attnInputs,
                named: local("attended"), shape: [queryWidth, tokens],
                attributes: GraphAttributes(
                    scale: scale,
                    headDimension: headDimension, headCount: heads,
                    keyValueHeadCount: keyValueHeads,
                    layerIndex: slot,
                    isBidirectional: isBidirectional ? true : nil,
                    slidingWindow: slidingWindow,
                    readsSharedCache: ownsKV ? nil : true,
                    flashDecodeSplits: flashDecodeSplits,
                    kvCacheIsQuantised: kvCacheIsQuantised ? true : nil,
                    kvCacheIsTurboQuant: kvCacheIsTurboQuant ? true : nil)),
            by: outputGate, width: queryWidth, into: &builder)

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

    private func emitKeyValueInputs(
        into builder: inout DecodeGraphBuilder,
        reading streams: (normalised: String, rotatedQueries: String),
        geometry: (heads: Int, dim: Int),
        rotary: (tables: DecodeGraphBuilder.RotaryTables, attributes: GraphAttributes),
        of weights: ModelWeights
    ) throws(EngineError) -> [String] {
        guard ownsKV else { return [streams.rotatedQueries] }
        let keyWidth = geometry.heads * geometry.dim
        let tokens = builder.tokenCount
        let keys = try project(
            &builder, streams.normalised, by: (names.key, names.keyBias), named: local("k"),
            width: keyWidth, of: weights)
        let rawValues =
            (!weights.contains(names.value) && weights.contains(names.key))
            ? keys
            : try project(
                &builder, streams.normalised, by: (names.value, names.valueBias),
                named: local("v"), width: keyWidth, of: weights)
        let normalisedKeys = try normalisePerHead(
            &builder, keys, gain: names.keyNorm, shape: geometry,
            named: local("k_norm"), of: weights)
        let values =
            usesGemma4Attention
            ? try builder.emit(
                .rmsNorm, [rawValues], named: local("v_norm"),
                shape: [geometry.dim, geometry.heads * tokens],
                attributes: GraphAttributes(epsilon: architecture.normEpsilon))
            : rawValues
        let rotatedKeys = try builder.emit(
            .rope, [normalisedKeys, rotary.tables.keyCosine, rotary.tables.keySine],
            named: local("kr"), shape: [keyWidth, tokens], attributes: rotary.attributes)
        return [streams.rotatedQueries, rotatedKeys, values]
    }

    /// The feed-forward sub-block and its residual add.
    func emitFeedForward(
        into builder: inout DecodeGraphBuilder, reading afterAttention: String,
        of weights: ModelWeights
    ) throws(EngineError) -> String {
        let width = architecture.embeddingDimension
        let tokens = builder.tokenCount
        var normalisedAgain = afterAttention
        if let gain = names.feedForwardNorm {
            normalisedAgain = try builder.emit(
                .rmsNorm, [afterAttention, builder.constant(try weights.view(of: gain))],
                named: local("ffn_norm"), shape: [width, tokens],
                attributes: GraphAttributes(epsilon: architecture.normEpsilon))
        }
        let down: String
        if let moe = names.moe {
            down = try emitMoEFeedForward(
                into: &builder, reading: normalisedAgain, moe: moe, of: weights)
        } else {
            let feedForward = architecture.feedForwardDimension(atLayer: index)
            // Gate's bias is added by the projection, before the activation — `silu(Wx + b)` and `silu(Wx) + b` have the same shape and magnitude and are different models.
            let gate = try project(
                &builder, normalisedAgain, by: (names.gate, names.gateBias), named: local("gate"),
                width: feedForward, of: weights)
            let up = try project(
                &builder, normalisedAgain, by: (names.up, names.upBias), named: local("up"),
                width: feedForward, of: weights)
            let gated = try emitGate(
                &builder, activating: gate, by: Self.activation(architecture.activation),
                times: up, named: ("activated", "gated"), width: feedForward)
            down = try project(
                &builder, gated, by: (names.down, names.downBias), named: local("down"),
                width: width, of: weights)
        }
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

    /// Per-layer embedding block residual: `x + post_norm(proj(gelu_tanh(inp_gate(x)) * ple))`.
    private func emitPerLayerEmbedding(
        into builder: inout DecodeGraphBuilder, reading input: String, perLayerInput: String,
        tensors: (gate: String, proj: String, postNorm: String?), of weights: ModelWeights
    ) throws(EngineError) -> String {
        let width = architecture.embeddingDimension
        let tokens = builder.tokenCount
        let gateView = try weights.view(of: tensors.gate)
        let pleWidth = gateView.shape.dimensions.dropFirst().reduce(1, *)
        let gate = try project(
            &builder, input, by: (tensors.gate, nil), named: local("ple_gate"),
            width: pleWidth, of: weights)
        let gated = try emitGate(
            &builder, activating: gate, by: Self.activation(architecture.activation),
            times: perLayerInput, named: ("ple_act", "ple_gated"), width: pleWidth)
        let proj = try project(
            &builder, gated, by: (tensors.proj, nil), named: local("ple_proj"),
            width: width, of: weights)
        let post = try postNormalise(
            &builder, proj, gain: tensors.postNorm, named: local("ple_post"), of: weights)
        return try builder.emit(
            .add, [input, post], named: local("ple_out"), shape: [width, tokens])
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

    static func activation(_ kind: ActivationFunction) -> GraphOperation {
        switch kind {
            case .silu: .silu
            case .gelu: .gelu
            case .geluTanh: .geluTanh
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
    /// a `headDimension`-long gain normalises per head (Qwen3, Gemma 3/4), a
    /// `heads · headDimension`-long one normalises the whole projection
    /// (OLMo 2). The two must agree with the host path or the compiled region
    /// and the oracle compute different models.
    func normalisePerHead(
        _ builder: inout DecodeGraphBuilder, _ input: String, gain name: String?,
        shape: (heads: Int, dim: Int), named output: String, of weights: ModelWeights
    ) throws(EngineError) -> String {
        guard let name else { return input }
        let tokens = builder.tokenCount
        let gain = try weights.view(of: name)
        let width = shape.heads * shape.dim
        let elements = gain.shape.elementCount
        let perRow: Int
        switch elements {
            case shape.dim: perRow = shape.dim
            case width: perRow = width
            default:
                throw EngineError.shapeMismatch(expected: [shape.dim, width], actual: [elements])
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
