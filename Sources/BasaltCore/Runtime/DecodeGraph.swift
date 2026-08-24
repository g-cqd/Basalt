/// A whole decode step as one ``ComputeGraph``: embedding row in, logits out.
///
/// **Why the region is the whole model and not a block.** The unit of fusion is
/// whatever a backend submits in one go, and on the GPU submission was measured
/// at 145–193 µs per round trip against 2–6 µs for the buffer work each one
/// performs. A decode step issues 211 matmuls, so the three arrangements price
/// out as: one submission per operation 25.9 ms per token, one per layer
/// 5.16 ms, one per token 0.47 ms. Compiling a block would take the middle
/// number, which is still three times the entire budget llama.cpp spends on this
/// model. So the region is the token.
///
/// That is only possible because ``GraphOperation/attention`` exists. Without a
/// node that owns the key/value cache, every block has to return to the host
/// twice — once to append and once to reduce — and a region can be at most half
/// a block whatever else is fused.
///
/// **What stays outside.** Three terms, each for a stated reason:
///
/// - The embedding gather. It reads one row of `embeddingDimension` per token
///   against a table of `vocabulary · embeddingDimension`, so as a graph node it
///   would need a `gather` operation whose only purpose is to avoid 576 floats
///   of host work. It is the graph's input instead.
/// - Gemma's `sqrt(d)` scale on the embeddings, folded into that same gather.
/// - The `tanh` softcap on the final logits, for the reason
///   ``LanguageModel/softcap(_:)`` already gives: it must happen for every
///   backend including ones this package does not own, so it is not a term a
///   backend can forget.
///
/// **Prefill stays on the per-operation path**, and that is a measurement rather
/// than an omission. At 795 tokens the same 211 round trips are 31 ms against
/// 733 ms of GEMM — 4% — because prefill is compute-bound. A multi-token region
/// would also need a broadcast for projection biases, which this IR has no node
/// for; see ``TransformerBlockLowering``.
public enum DecodeGraph {
    /// Lowers one step of `weights` into a graph.
    ///
    /// - Parameters:
    ///   - layerCount: blocks to run, counted from the first.
    ///   - outputNorm: the gain of the normalisation before the head.
    ///   - head: the head's weights — the embedding tensor itself when the model
    ///     ties them. The embedding *table* is deliberately not named here: only
    ///     one row of it enters a step, and that row is the graph's input.
    ///   - tokenCount: positions per step. One; see the type's documentation.
    /// - Throws: ``EngineError/unsupportedArchitecture(feature:detail:)`` for a
    ///   term this IR cannot spell, ``EngineError/missingTensor(name:)`` for a
    ///   tensor the checkpoint does not have, or
    ///   ``EngineError/malformedField(_:)`` from the graph's own validation.
    /// - Complexity: O(*layers*) nodes and O(*layers*) header lookups. No tensor
    ///   bytes are read: constants are ``TensorView``s over the mapping.
    public static func lower(
        of weights: ModelWeights, support: ArchitectureSupport, layerCount: Int,
        outputNorm: String, head: String, tokenCount: Int = 1
    ) throws(EngineError) -> ComputeGraph {
        let architecture = weights.architecture
        guard tokenCount == 1 else {
            throw EngineError.unsupportedArchitecture(
                feature: "a compiled region over more than one token",
                detail:
                    "this lowering adds a projection bias with an elementwise add, which is exact "
                    + "only where a bias row and an output row are the same shape. Prefill runs "
                    + "the per-operation path, where submission is 4% of the wall time rather "
                    + "than 95%")
        }
        let width = architecture.embeddingDimension
        let tables = DecodeGraphBuilder.RotaryTables.standard
        let inputs = try inputValues(of: architecture, tokenCount: tokenCount)
        var builder = DecodeGraphBuilder(
            tokenCount: tokenCount, inputs: inputs.map(\.name))

        var stream = Self.hiddenName
        for index in 0..<layerCount {
            let lowering = TransformerBlockLowering(
                index: index, names: try LayerTensorNames(layer: index, in: weights),
                architecture: architecture, attentionScale: support.attentionScale)
            stream = try lowering.emit(
                into: &builder, reading: stream, rotary: tables, of: weights)
        }

        let normalised = try builder.emit(
            .rmsNorm, [stream, builder.constant(try weights.view(of: outputNorm))],
            named: "output_norm", shape: [width, tokenCount],
            attributes: GraphAttributes(epsilon: architecture.normEpsilon))
        try builder.emit(
            .matmul, [normalised, builder.constant(try weights.view(of: head))],
            named: logitsName, shape: [architecture.vocabularySize, tokenCount],
            attributes: GraphAttributes(transposeRight: true))

        let graph = ComputeGraph(
            name: "decode.\(architecture.architecture).\(layerCount)x\(width)",
            inputs: inputs,
            outputs: [
                GraphValue(
                    name: logitsName,
                    shape: try TensorShape([architecture.vocabularySize, tokenCount]),
                    dataType: .float32)
            ],
            constants: builder.constants, nodes: builder.nodes)
        try graph.validate()
        return graph
    }

    /// The residual stream entering the first block: the embedding row, scaled.
    public static let hiddenName = "hidden"

    /// The only value read back per token.
    public static let logitsName = "logits"

    /// Everything supplied per token, in the order a caller should allocate it.
    ///
    /// - Complexity: O(1).
    public static func inputValues(
        of architecture: ArchitectureMetadata, tokenCount: Int = 1
    ) throws(EngineError) -> [GraphValue] {
        let queryWidth = architecture.headCount * architecture.headDimension
        let keyWidth = architecture.keyValueHeadCount * architecture.headDimension
        let tables = DecodeGraphBuilder.RotaryTables.standard
        func value(_ name: String, _ width: Int) throws(EngineError) -> GraphValue {
            GraphValue(
                name: name, shape: try TensorShape([width, tokenCount]), dataType: .float32)
        }
        return [
            try value(hiddenName, architecture.embeddingDimension),
            try value(tables.queryCosine, queryWidth),
            try value(tables.querySine, queryWidth),
            try value(tables.keyCosine, keyWidth),
            try value(tables.keySine, keyWidth),
        ]
    }
}
