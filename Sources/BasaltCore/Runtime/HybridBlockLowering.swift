import func Foundation.expf

/// The blocks of a hybrid model, and the attention blocks that carry a gate or turn only part of a head, written out
/// as `GraphNode`s. Like `TransformerBlockLowering`, deliberately not a second implementation: every term is the
/// one `TransformerLayer` and `GatedDeltaNet` compute, in the same order, so a checkpoint whose terms this cannot
/// express is refused, not approximated. The feed-forward half is `TransformerBlockLowering`'s own.
struct HybridBlockLowering {
    let index: Int
    let names: LayerTensorNames
    let architecture: ArchitectureMetadata
    let attentionScale: Float
    let attentionSoftcap: Float?

    /// Whether `architecture` has any block the plain lowering cannot write: a linear-attention block, a gated
    /// attention output, or a rotation of part of a head.
    static func applies(to architecture: ArchitectureMetadata) -> Bool {
        architecture.hybrid != nil || architecture.attentionOutputGate
            || architecture.ropeDimension != architecture.headDimension
    }

    private var plain: TransformerBlockLowering {
        TransformerBlockLowering(
            index: index, names: names, architecture: architecture,
            attentionScale: attentionScale, attentionSoftcap: attentionSoftcap)
    }

    private func local(_ suffix: String) -> String { "blk\(index).\(suffix)" }

    func emit(
        into builder: inout DecodeGraphBuilder, reading input: String,
        rotary: DecodeGraphBuilder.RotaryTables, of weights: ModelWeights
    ) throws(EngineError) -> String {
        if let cap = attentionSoftcap {
            throw EngineError.unsupportedArchitecture(
                feature: "attention logit softcapping in a compiled region",
                detail:
                    "the checkpoint caps its attention scores at \(cap), which GraphOperation.attention has no attribute for"
            )
        }
        let afterMixer: String
        if architecture.isLinearAttention(layer: index) {
            afterMixer = try emitLinearAttention(into: &builder, reading: input, of: weights)
        } else {
            afterMixer = try emitAttention(
                into: &builder, reading: input, rotary: rotary, of: weights)
        }
        return try plain.emitFeedForward(into: &builder, reading: afterMixer, of: weights)
    }

    // MARK: - Gated delta-net

    /// The widest key row the delta-rule kernel holds in registers, and the taps the convolution kernel unrolls.
    static let maximumKeyHeadDimension = 512
    static let maximumConvolutionWidth = 8

    private func emitLinearAttention(
        into builder: inout DecodeGraphBuilder, reading input: String, of weights: ModelWeights
    ) throws(EngineError) -> String {
        guard let linear = names.linearAttention, let hybrid = architecture.hybrid,
            let slot = architecture.recurrentSlot(ofLayer: index),
            let gain = names.attentionNorm
        else {
            throw EngineError.unsupportedArchitecture(
                feature: "linear-attention block", detail: "block \(index) is not one")
        }
        let geometry = hybrid.linearAttention
        try Self.require(geometry)
        let width = architecture.embeddingDimension
        let tokens = builder.tokenCount
        let heads = geometry.valueHeadCount
        let valueWidth = geometry.valueWidth
        let channels = geometry.convolutionChannels
        let epsilon = architecture.normEpsilon
        let state = GraphAttributes(recurrentSlot: slot, linearGeometry: geometry)

        let normalised = try builder.emit(
            .rmsNorm, [input, builder.constant(try weights.view(of: gain))],
            named: local("attn_norm"), shape: [width, tokens],
            attributes: GraphAttributes(epsilon: epsilon))
        let mixed = try plain.project(
            &builder, normalised, by: (linear.qkv, nil), named: local("qkv"), width: channels,
            of: weights)
        let gate = try plain.project(
            &builder, normalised, by: (linear.gate, nil), named: local("z"), width: valueWidth,
            of: weights)
        let beta = try plain.project(
            &builder, normalised, by: (linear.beta, nil), named: local("beta"), width: heads,
            of: weights)
        let alpha = try plain.project(
            &builder, normalised, by: (linear.alpha, nil), named: local("alpha"), width: heads,
            of: weights)

        let convolved = try builder.emit(
            .convolution, [mixed, builder.constant(try weights.view(of: linear.convolution))],
            named: local("conv"), shape: [channels, tokens], attributes: state)
        var normalising = state
        normalising.epsilon = epsilon
        normalising.scale = 1 / Float(geometry.keyHeadDimension).squareRoot()
        let queriesAndKeys = try builder.emit(
            .l2Norm, [convolved], named: local("qk"), shape: [2 * geometry.keyWidth, tokens],
            attributes: normalising)
        let recurrence = try builder.emit(
            .deltaRule,
            [
                queriesAndKeys, convolved, beta, alpha,
                builder.constant(try weights.view(of: linear.timeStepBias)),
                builder.constant(try decayRate(linear, of: weights))
            ],
            named: local("delta"), shape: [valueWidth, tokens], attributes: state)

        // `rmsnorm(o) · gain · silu(z)` over each value head: an ordinary per-head normalisation, then the gate
        // every feed-forward already has, so neither needs a node of its own.
        let normalisedHeads = try builder.emit(
            .rmsNorm, [recurrence, builder.constant(try weights.view(of: linear.norm))],
            named: local("delta_norm"), shape: [geometry.valueHeadDimension, heads * tokens],
            attributes: GraphAttributes(epsilon: epsilon))
        let activated = try builder.emit(
            .silu, [gate], named: local("z_activated"), shape: [valueWidth, tokens])
        let gated = try builder.emit(
            .multiply, [normalisedHeads, activated], named: local("delta_gated"),
            shape: [valueWidth, tokens])

        let projected = try plain.project(
            &builder, gated, by: (linear.output, nil), named: local("ssm_out"), width: width,
            of: weights)
        return try builder.emit(
            .add, [input, projected], named: local("residual"), shape: [width, tokens])
    }

    private static func require(_ geometry: LinearAttentionGeometry) throws(EngineError) {
        guard geometry.convolutionWidth >= 2, geometry.convolutionWidth <= maximumConvolutionWidth
        else {
            throw EngineError.unsupportedArchitecture(
                feature: "a \(geometry.convolutionWidth)-tap convolution in a compiled region",
                detail:
                    "the kernel unrolls between 2 and \(maximumConvolutionWidth) taps, which is "
                    + "every checkpoint this engine reads")
        }
        guard geometry.keyHeadDimension % 4 == 0,
            geometry.keyHeadDimension <= maximumKeyHeadDimension
        else {
            throw EngineError.unsupportedArchitecture(
                feature: "a key head of \(geometry.keyHeadDimension) elements in a compiled region",
                detail:
                    "the delta-rule kernel keeps a row of the state in registers as float4 lanes: "
                    + "a multiple of four, at most \(maximumKeyHeadDimension)")
        }
    }

    /// The decay rate as the recurrence multiplies by it, already negative: GGUF stores `-exp(A_log)`, and a
    /// checkpoint that stores `A_log` itself gets the same transformation here, once, rather than per token.
    private func decayRate(
        _ linear: LinearAttentionTensorNames, of weights: ModelWeights
    ) throws(EngineError) -> TensorView {
        let stored = try weights.view(of: linear.decay)
        guard linear.decayIsLogarithm else { return stored }
        let values = try stored.materialisedFloat32()
        var rate = MutableTensor(
            dataType: .float32, shape: try TensorShape([values.count]))
        rate.withMutableSpan(of: Float.self) { span in
            for position in values.indices { span[position] = -expf(values[position]) }
        }
        return try rate.view(named: local("decay_rate"))
    }

    // MARK: - Gated, partially rotated attention

    private func emitAttention(
        into builder: inout DecodeGraphBuilder, reading input: String,
        rotary: DecodeGraphBuilder.RotaryTables, of weights: ModelWeights
    ) throws(EngineError) -> String {
        guard let slot = architecture.attentionSlot(ofLayer: index) else {
            throw EngineError.unsupportedArchitecture(
                feature: "attention block", detail: "block \(index) keeps no key/value slot")
        }
        let width = architecture.embeddingDimension
        let heads = architecture.headCount
        let keyValueHeads = architecture.keyValueHeadCount
        let headDimension = architecture.headDimension
        let queryWidth = heads * headDimension
        let keyWidth = keyValueHeads * headDimension
        let tokens = builder.tokenCount

        var normalised = input
        if let gain = names.attentionNorm {
            normalised = try builder.emit(
                .rmsNorm, [input, builder.constant(try weights.view(of: gain))],
                named: local("attn_norm"), shape: [width, tokens],
                attributes: GraphAttributes(epsilon: architecture.normEpsilon))
        }

        var (queries, outputGate) = try emitQueries(
            into: &builder, reading: normalised, of: weights)
        let keys = try plain.project(
            &builder, normalised, by: (names.key, names.keyBias), named: local("k"),
            width: keyWidth, of: weights)
        let values = try plain.project(
            &builder, normalised, by: (names.value, names.valueBias), named: local("v"),
            width: keyWidth, of: weights)

        queries = try plain.normalisePerHead(
            &builder, queries, gain: names.queryNorm, heads: heads, named: local("q_norm"),
            of: weights)
        let normalisedKeys = try plain.normalisePerHead(
            &builder, keys, gain: names.keyNorm, heads: keyValueHeads, named: local("k_norm"),
            of: weights)

        let rotation = try rotation()
        let rotatedQueries = try builder.emit(
            .rope, [queries, rotary.queryCosine, rotary.querySine],
            named: local("qr"), shape: [queryWidth, tokens], attributes: rotation)
        let rotatedKeys = try builder.emit(
            .rope, [normalisedKeys, rotary.keyCosine, rotary.keySine],
            named: local("kr"), shape: [keyWidth, tokens], attributes: rotation)

        var attended = try builder.emit(
            .attention, [rotatedQueries, rotatedKeys, values],
            named: local("attended"), shape: [queryWidth, tokens],
            attributes: GraphAttributes(
                scale: attentionScale / Float(headDimension).squareRoot(),
                headDimension: headDimension, headCount: heads,
                keyValueHeadCount: keyValueHeads, layerIndex: slot))
        if let outputGate {
            // `attended · sigmoid(gate)`: the activation immediately before its multiply, which is the shape a
            // gated feed-forward has and the one the backend folds into one launch.
            let squashed = try builder.emit(
                .sigmoid, [outputGate], named: local("attn_gate_activated"),
                shape: [queryWidth, tokens])
            attended = try builder.emit(
                .multiply, [attended, squashed], named: local("attended_gated"),
                shape: [queryWidth, tokens])
        }

        let projected = try plain.project(
            &builder, attended, by: (names.attentionOutput, names.attentionOutputBias),
            named: local("attn_out"), width: width, of: weights)
        return try builder.emit(
            .add,
            [
                input,
                try plain.postNormalise(
                    &builder, projected, gain: names.attentionPostNorm, named: local("attn_post"),
                    of: weights)
            ],
            named: local("residual"), shape: [width, tokens])
    }

    /// The queries, and the output gate when the checkpoint has one: its query projection is twice as wide, each
    /// head's `headDimension` query values followed by its `headDimension` gate values.
    private func emitQueries(
        into builder: inout DecodeGraphBuilder, reading normalised: String, of weights: ModelWeights
    ) throws(EngineError) -> (queries: String, gate: String?) {
        let heads = architecture.headCount
        let headDimension = architecture.headDimension
        let queryWidth = heads * headDimension
        let tokens = builder.tokenCount
        guard architecture.attentionOutputGate else {
            return (
                try plain.project(
                    &builder, normalised, by: (names.query, names.queryBias), named: local("q"),
                    width: queryWidth, of: weights), nil
            )
        }
        let both = try plain.project(
            &builder, normalised, by: (names.query, names.queryBias), named: local("q_full"),
            width: 2 * queryWidth, of: weights)
        let half = GraphAttributes(headDimension: headDimension, headCount: heads)
        return (
            try builder.emit(
                .querySplit, [both], named: local("q"), shape: [queryWidth, tokens],
                attributes: Self.part(0, of: half)),
            try builder.emit(
                .querySplit, [both], named: local("attn_gate"), shape: [queryWidth, tokens],
                attributes: Self.part(1, of: half))
        )
    }

    private static func part(_ part: Int, of attributes: GraphAttributes) -> GraphAttributes {
        var attributes = attributes
        attributes.part = part
        return attributes
    }

    /// The rotation both queries and keys get. A rotation of part of a head is halved-pairing only: the pairing the
    /// checkpoint family uses, and the only one the host oracle's partial rotation implements.
    private func rotation() throws(EngineError) -> GraphAttributes {
        var attributes = GraphAttributes(
            theta: architecture.ropeTheta, pairing: architecture.ropePairing,
            headDimension: architecture.headDimension)
        guard architecture.ropeDimension < architecture.headDimension else { return attributes }
        guard architecture.ropePairing == .halved, architecture.ropeDimension % 2 == 0 else {
            throw EngineError.unsupportedArchitecture(
                feature: "an interleaved or odd partial rotation in a compiled region",
                detail:
                    "the rotation of the first \(architecture.ropeDimension) of "
                    + "\(architecture.headDimension) elements is halved-pairing only")
        }
        attributes.rotaryDimension = architecture.ropeDimension
        return attributes
    }
}
