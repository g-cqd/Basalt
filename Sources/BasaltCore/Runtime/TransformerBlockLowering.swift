/// One transformer block, written out as ``GraphNode``s instead of executed.
///
/// **Why a second description of the same block exists.** ``TransformerLayer``
/// runs the block by calling the dispatcher once per operation, and each of
/// those calls is a synchronous round trip to whatever backend won the quote. On
/// the GPU that round trip measured 145–193 µs against 2–6 µs for the buffer
/// work it performs, and a decode step issues 211 of them: 25.9 ms per token of
/// pure submission latency, against a weights roof of ~1.55 ms. The same 211
/// kernels encoded into *one* command buffer measured 0.47 ms. Nothing about the
/// arithmetic changes between those two numbers — only who decides when to
/// submit — so the fix is to stop describing the block as a sequence of calls
/// and start describing it as a graph somebody else submits once.
///
/// This lowering is that description. It is deliberately not a second
/// implementation: every term it emits is the term ``TransformerLayer``
/// computes, in the same order, resolved through the same ``LayerTensorNames``,
/// and a checkpoint whose terms this cannot express is refused here rather than
/// approximated — which is the same rule ``ArchitectureSupport`` follows and for
/// the same reason. A block quietly missing a normalisation produces fluent text
/// and there is no test downstream that would notice.
///
/// ### It lowers any number of positions, and the one term that noticed is named
/// This used to be a decode-only lowering, refused above one token because a
/// projection bias is `n` values against an `n × tokens` output and was added
/// with an ordinary elementwise ``GraphOperation/add`` — exact only where those
/// two are the same shape, which is only at a decode step. That is now spelled:
/// the bias add carries ``GraphAttributes/rowLength``, always, so the broadcast
/// is a stated property of the node rather than a coincidence of widths, and a
/// backend that cannot honour it refuses rather than reading past the bias.
///
/// Everything else here was already width-agnostic. Each node's shape is written
/// `[width, tokens]` from ``DecodeGraphBuilder/tokenCount``, the rotation tables
/// are per position by construction, and ``GraphOperation/attention`` masks
/// causally by a bound on its own loop. The reason a multi-token region is worth
/// building changed rather than the arithmetic: not to amortise submission —
/// prefill spends only ~4% of its wall time there — but because the attention
/// reduction and the elementwise terms were running on the host, at ~45% and
/// ~26% of a 2.6-second prefill, and a region is what puts them on the GPU at
/// all.
struct TransformerBlockLowering {
    /// Which block this is, and therefore which slice of the cache its attention
    /// owns.
    let index: Int

    let names: LayerTensorNames
    let architecture: ArchitectureMetadata

    /// What the checkpoint's RoPE scaling multiplies the attention logits by.
    let attentionScale: Float

    /// What the checkpoint squashes the attention scores towards inside the
    /// softmax, and `nil` for the checkpoints that do not cap them.
    ///
    /// Carried in order to be *refused*, which is the one thing this file can
    /// do about it honestly. ``GraphOperation/attention`` fuses the score, the
    /// mask, the softmax and the weighted sum into one node, and the only thing
    /// ``GraphAttributes`` says about what happens between the score and its
    /// exponential is ``GraphAttributes/scale``. A new attribute beside it would
    /// be read by whichever backend was taught about it and silently ignored by
    /// the rest — and a cap applied by one path and not another is worse than a
    /// cap applied by none, because the two paths would then disagree about what
    /// the checkpoint means while both producing fluent text.
    let attentionSoftcap: Float?

    /// Emits this block's nodes into `builder`, reading `input` and returning the
    /// name of its output value.
    ///
    /// - Parameters:
    ///   - input: the residual stream arriving at this block,
    ///     `[embeddingDimension, tokens]`.
    ///   - rotary: the names of the four per-token rotation tables, which every
    ///     block shares because they depend on the positions and nothing else.
    /// - Throws: ``EngineError/unsupportedArchitecture(feature:detail:)`` for a
    ///   term this IR cannot spell, ``EngineError/missingTensor(name:)`` for a
    ///   tensor the checkpoint does not have, or
    ///   ``EngineError/invalidShape(dimensions:)`` from a value's shape.
    /// - Complexity: O(1) nodes — sixteen for the llama shape, up to twenty-six
    ///   with every optional term a checkpoint can ship.
    func emit(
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
        func local(_ suffix: String) -> String { "blk\(index).\(suffix)" }

        if let cap = attentionSoftcap {
            throw EngineError.unsupportedArchitecture(
                feature: "attention logit softcapping in a compiled region",
                detail:
                    "the checkpoint squashes every attention score through `\(cap) · tanh(x / "
                    + "\(cap))` before the softmax, and GraphOperation.attention has no attribute "
                    + "for it. This block runs through the per-operation path instead, where "
                    + "SoftmaxRequest.softcap carries the term")
        }

        // --- Attention ---
        let normalised = try builder.emit(
            .rmsNorm, [input, builder.constant(try weights.view(of: names.attentionNorm))],
            named: local("attn_norm"), shape: [width, tokens],
            attributes: GraphAttributes(epsilon: architecture.normEpsilon))

        let queries = try project(
            &builder, normalised, by: names.query, bias: names.queryBias,
            named: local("q"), width: queryWidth, of: weights)
        let keys = try project(
            &builder, normalised, by: names.key, bias: names.keyBias,
            named: local("k"), width: keyWidth, of: weights)
        let values = try project(
            &builder, normalised, by: names.value, bias: names.valueBias,
            named: local("v"), width: keyWidth, of: weights)

        // Between the projection and the rotation, which is where Gemma3 and
        // Qwen3 put it. The row the normalisation reduces over is one *head*,
        // not one token, so the value is re-declared `[headDimension, heads ·
        // tokens]` — the same bytes described the way this block's reduction
        // axis actually runs, which is exactly what ``TransformerLayer`` does
        // with a reinterpreting `MutableTensor`.
        let normalisedQueries = try normalisePerHead(
            &builder, queries, gain: names.queryNorm, heads: heads,
            headDimension: headDimension, tokens: tokens, named: local("q_norm"), of: weights)
        let normalisedKeys = try normalisePerHead(
            &builder, keys, gain: names.keyNorm, heads: keyValueHeads,
            headDimension: headDimension, tokens: tokens, named: local("k_norm"), of: weights)

        let rotation = GraphAttributes(
            theta: architecture.ropeTheta, pairing: architecture.ropePairing,
            headDimension: headDimension)
        let rotatedQueries = try builder.emit(
            .rope, [normalisedQueries, rotary.queryCosine, rotary.querySine],
            named: local("qr"), shape: [queryWidth, tokens], attributes: rotation)
        let rotatedKeys = try builder.emit(
            .rope, [normalisedKeys, rotary.keyCosine, rotary.keySine],
            named: local("kr"), shape: [keyWidth, tokens], attributes: rotation)

        let attended = try builder.emit(
            .attention, [rotatedQueries, rotatedKeys, values],
            named: local("attended"), shape: [queryWidth, tokens],
            attributes: GraphAttributes(
                scale: attentionScale / Float(headDimension).squareRoot(),
                headDimension: headDimension, headCount: heads,
                keyValueHeadCount: keyValueHeads, layerIndex: index))

        let projected = try project(
            &builder, attended, by: names.attentionOutput, bias: names.attentionOutputBias,
            named: local("attn_out"), width: width, of: weights)
        let afterAttention = try builder.emit(
            .add,
            [
                input,
                try postNormalise(
                    &builder, projected, gain: names.attentionPostNorm, width: width,
                    tokens: tokens, named: local("attn_post"), of: weights),
            ],
            named: local("residual"), shape: [width, tokens])

        // --- Feed-forward ---
        let normalisedAgain = try builder.emit(
            .rmsNorm,
            [afterAttention, builder.constant(try weights.view(of: names.feedForwardNorm))],
            named: local("ffn_norm"), shape: [width, tokens],
            attributes: GraphAttributes(epsilon: architecture.normEpsilon))
        let feedForward = architecture.feedForwardDimension
        // The gate's bias is added by the projection and therefore *before* the
        // activation below, which is the one ordering point in the feed-forward:
        // `silu(Wx + b)` and `silu(Wx) + b` have the same shape and the same
        // magnitude and are different models.
        let gate = try project(
            &builder, normalisedAgain, by: names.gate, bias: names.gateBias,
            named: local("gate"), width: feedForward, of: weights)
        let up = try project(
            &builder, normalisedAgain, by: names.up, bias: names.upBias,
            named: local("up"), width: feedForward, of: weights)
        let activated = try builder.emit(
            try Self.activation(architecture.activation), [gate],
            named: local("activated"), shape: [feedForward, tokens])
        let gated = try builder.emit(
            .multiply, [activated, up], named: local("gated"), shape: [feedForward, tokens])
        let down = try project(
            &builder, gated, by: names.down, bias: names.downBias,
            named: local("down"), width: width, of: weights)
        return try builder.emit(
            .add,
            [
                afterAttention,
                try postNormalise(
                    &builder, down, gain: names.feedForwardPostNorm, width: width, tokens: tokens,
                    named: local("ffn_post"), of: weights),
            ],
            named: local("out"), shape: [width, tokens])
    }

    /// The graph operation that spells `kind`.
    ///
    /// - Throws: ``EngineError/unsupportedArchitecture(feature:detail:)`` for
    ///   ``ActivationFunction/geluTanh``, which ``GraphOperation`` has no case
    ///   for and which differs from the exact form by up to 0.003 absolute —
    ///   small until it is the difference between two token logits. Refused
    ///   rather than substituted; the caller keeps the per-operation path, which
    ///   computes the right one.
    /// - Complexity: O(1).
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

    // MARK: - Terms

    /// One linear projection, with whatever bias the checkpoint ships beside it.
    ///
    /// The bias is a separate ``GraphOperation/add`` rather than a third operand
    /// on the matmul, because a three-operand matmul would be a new contract for
    /// every graph backend to honour and this is one node against a projection's
    /// `n · k` multiply-accumulates. The add declares
    /// ``GraphAttributes/rowLength``, so that "one bias row applied to every
    /// position" is a property of the node at every width rather than an
    /// accident of `n == n · 1`.
    ///
    /// - Complexity: O(1) — one node, two with a bias.
    private func project(
        _ builder: inout DecodeGraphBuilder, _ input: String, by name: String, bias biasName: String?,
        named output: String, width: Int, of weights: ModelWeights
    ) throws(EngineError) -> String {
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

    /// Normalises each head over its own width, or hands the value back
    /// untouched when the checkpoint has no such gain.
    ///
    /// - Complexity: O(1) — one node, or none.
    private func normalisePerHead(
        _ builder: inout DecodeGraphBuilder, _ input: String, gain name: String?, heads: Int,
        headDimension: Int, tokens: Int, named output: String, of weights: ModelWeights
    ) throws(EngineError) -> String {
        guard let name else { return input }
        return try builder.emit(
            .rmsNorm, [input, builder.constant(try weights.view(of: name))],
            named: output, shape: [headDimension, heads * tokens],
            attributes: GraphAttributes(epsilon: architecture.normEpsilon))
    }

    /// Normalises a sub-block's output on its way back to the residual stream,
    /// or hands it back untouched.
    ///
    /// - Complexity: O(1) — one node, or none.
    private func postNormalise(
        _ builder: inout DecodeGraphBuilder, _ input: String, gain name: String?, width: Int,
        tokens: Int, named output: String, of weights: ModelWeights
    ) throws(EngineError) -> String {
        guard let name else { return input }
        return try builder.emit(
            .rmsNorm, [input, builder.constant(try weights.view(of: name))],
            named: output, shape: [width, tokens],
            attributes: GraphAttributes(epsilon: architecture.normEpsilon))
    }
}
