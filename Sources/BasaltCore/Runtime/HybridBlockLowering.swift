import func Foundation.expf

/// What a hybrid model's blocks add to `TransformerBlockLowering`: the gated delta-net block, and an attention block
/// that carries a gate on its output or turns only part of a head. Deliberately not a second lowering: every term is
/// the one `TransformerLayer` and `GatedDeltaNet` compute, in the same order, so a checkpoint whose terms this cannot
/// express is refused, not approximated.
extension TransformerBlockLowering {
    // MARK: - Gated delta-net

    /// The widest key row the delta-rule kernel holds in registers, and the taps the convolution kernel unrolls.
    static let maximumKeyHeadDimension = 128
    static let maximumConvolutionWidth = 8

    func emitLinearAttention(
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

        let normalised = try emitNorm(
            &builder, input, gain: gain, named: local("attn_norm"), shape: [width, tokens],
            of: weights)
        // The four projections of one normalised row: the channels to convolve, the output gate `z`, and the two
        // per-head scalars.
        let projections = [
            (linear.qkv, "qkv", channels), (linear.gate, "z", valueWidth),
            (linear.beta, "beta", heads), (linear.alpha, "alpha", heads)
        ]
        var projected: [String] = []
        for (weight, name, outputWidth) in projections {
            projected.append(
                try project(
                    &builder, normalised, by: (weight, nil), named: local(name),
                    width: outputWidth, of: weights))
        }
        let (mixed, gate, beta, alpha) = (projected[0], projected[1], projected[2], projected[3])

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
        let normalisedHeads = try emitNorm(
            &builder, recurrence, gain: linear.norm, named: local("delta_norm"),
            shape: [geometry.valueHeadDimension, heads * tokens], of: weights)
        let gated = try emitGate(
            &builder, activating: gate, by: .silu, times: normalisedHeads,
            named: ("z_activated", "delta_gated"), width: valueWidth)

        let output = try project(
            &builder, gated, by: (linear.output, nil), named: local("ssm_out"), width: width,
            of: weights)
        return try builder.emit(
            .add, [input, output], named: local("residual"), shape: [width, tokens])
    }

    /// A normalisation with a gain read from the checkpoint, over rows of `shape`'s leading extent.
    private func emitNorm(
        _ builder: inout DecodeGraphBuilder, _ input: String, gain: String, named name: String,
        shape: [Int], of weights: ModelWeights
    ) throws(EngineError) -> String {
        try builder.emit(
            .rmsNorm, [input, builder.constant(try weights.view(of: gain))], named: name,
            shape: shape, attributes: GraphAttributes(epsilon: architecture.normEpsilon))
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

    /// The queries, and the output gate when the checkpoint has one: its query projection is twice as wide, each
    /// head's `headDimension` query values followed by its `headDimension` gate values.
    func emitQueries(
        into builder: inout DecodeGraphBuilder, reading normalised: String, of weights: ModelWeights
    ) throws(EngineError) -> (queries: String, gate: String?) {
        let heads = architecture.headCount
        let headDimension = architecture.headDimension
        let queryWidth = heads * headDimension
        let tokens = builder.tokenCount
        guard architecture.attentionOutputGate else {
            return (
                try project(
                    &builder, normalised, by: (names.query, names.queryBias), named: local("q"),
                    width: queryWidth, of: weights), nil
            )
        }
        let both = try project(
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

    /// `attended · sigmoid(gate)`.
    func gated(
        _ attended: String, by gate: String?, into builder: inout DecodeGraphBuilder
    ) throws(EngineError) -> String {
        guard let gate else { return attended }
        return try emitGate(
            &builder, activating: gate, by: .sigmoid, times: attended,
            named: ("attn_gate_activated", "attended_gated"),
            width: architecture.headCount * architecture.headDimension)
    }

    private static func part(_ part: Int, of attributes: GraphAttributes) -> GraphAttributes {
        var attributes = attributes
        attributes.part = part
        return attributes
    }

    /// The rotation both queries and keys get. A rotation of part of a head is halved-pairing only: the pairing the
    /// checkpoint family uses, and the only one the host oracle's partial rotation implements.
    func rotation() throws(EngineError) -> GraphAttributes {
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
