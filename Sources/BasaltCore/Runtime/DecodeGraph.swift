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
/// **Prefill is the same region at a different width, for a different reason.**
/// It used to be refused above one token, on the ground that submission is only
/// ~4% of a prefill's wall time so there was nothing to amortise. That was true
/// and it was the wrong question: the other 96% was ~45% host-side attention
/// reduction and ~26% norms, rotations and activations on the scalar oracle, and
/// a region is not a way of *batching* those — it is the only way of getting
/// them onto the GPU at all. So the same lowering runs at any width, and
/// ``head`` becomes optional: a prefill wants the logits of one position out of
/// hundreds, so it ends the region at the normalisation and runs the head over
/// that single row outside it, exactly as ``LanguageModel/logitsOfLastPosition``
/// already does. Keeping the head inside would multiply it by the batch — 45
/// GFLOP of the 214 a 795-token prompt needs, to discard 794 rows of it.
public enum DecodeGraph {
    /// Lowers `tokenCount` positions of `weights` into a graph.
    ///
    /// - Parameters:
    ///   - layerCount: blocks to run, counted from the first.
    ///   - outputNorm: the gain of the normalisation before the head.
    ///   - head: the head's weights — the embedding tensor itself when the model
    ///     ties them — or `nil` to end the region at the normalisation and
    ///     output the residual stream instead. The embedding *table* is
    ///     deliberately not named here: only the named rows enter a step, and
    ///     they are the graph's input.
    ///   - tokenCount: positions per step. One for a decode step; a prompt
    ///     chunk for a prefill.
    /// - Throws: ``EngineError/unsupportedArchitecture(feature:detail:)`` for a
    ///   term this IR cannot spell, ``EngineError/missingTensor(name:)`` for a
    ///   tensor the checkpoint does not have, or
    ///   ``EngineError/malformedField(_:)`` from the graph's own validation.
    /// - Complexity: O(*layers*) nodes and O(*layers*) header lookups. No tensor
    ///   bytes are read: constants are ``TensorView``s over the mapping.
    public static func lower(
        of weights: ModelWeights, support: ArchitectureSupport, layerCount: Int,
        outputNorm: String, head: String?, tokenCount: Int = 1
    ) throws(EngineError) -> ComputeGraph {
        let architecture = weights.architecture
        guard tokenCount >= 1 else {
            throw EngineError.invalidShape(dimensions: [tokenCount])
        }
        let width = architecture.embeddingDimension
        // Four tables for the whole region, filled once per step from one
        // frequency series — which is only the same computation the blocks do
        // when every block turns by that series. A Gemma 3 gives its local
        // blocks a base of 10 000 and its global blocks 1 000 000, so a shared
        // table would rotate five sixths of the stack by a wavelength a hundred
        // times too long. Declined rather than solved here: solving it means
        // four tables per distinct base and a `rope` node that says which pair
        // it reads, and until that exists the per-operation path is the one that
        // computes the checkpoint.
        guard !support.rotary.variesByLayer else {
            throw EngineError.unsupportedArchitecture(
                feature: "per-layer rotary bases in a compiled region",
                detail:
                    "the checkpoint turns its local blocks by \(support.rotary.localBase ?? 0) and "
                    + "its global blocks by \(support.rotary.globalBase), and a region shares one "
                    + "set of rotation tables across every block. This model runs through the "
                    + "per-operation path, where each block carries its own series")
        }
        let tables = DecodeGraphBuilder.RotaryTables.standard
        let inputs = try inputValues(of: architecture, tokenCount: tokenCount)
        var builder = DecodeGraphBuilder(
            tokenCount: tokenCount, inputs: inputs.map(\.name))

        var stream = Self.hiddenName
        for index in 0..<layerCount {
            let lowering = TransformerBlockLowering(
                index: index, names: try LayerTensorNames(layer: index, in: weights),
                architecture: architecture, attentionScale: support.attentionScale,
                attentionSoftcap: support.attentionLogitSoftcap)
            stream = try lowering.emit(
                into: &builder, reading: stream, rotary: tables, of: weights)
        }

        let normalised = try builder.emit(
            .rmsNorm, [stream, builder.constant(try weights.view(of: outputNorm))],
            named: normalisedName, shape: [width, tokenCount],
            attributes: GraphAttributes(epsilon: architecture.normEpsilon))

        let output: GraphValue
        if let head {
            try builder.emit(
                .matmul, [normalised, builder.constant(try weights.view(of: head))],
                named: logitsName, shape: [architecture.vocabularySize, tokenCount],
                attributes: GraphAttributes(transposeRight: true))
            output = GraphValue(
                name: logitsName,
                shape: try TensorShape([architecture.vocabularySize, tokenCount]),
                dataType: .float32)
        } else {
            output = GraphValue(
                name: normalised, shape: try TensorShape([width, tokenCount]),
                dataType: .float32)
        }

        let kind = head == nil ? "prefill" : "decode"
        let graph = ComputeGraph(
            name: "\(kind).\(architecture.architecture).\(layerCount)x\(width)@\(tokenCount)",
            inputs: inputs, outputs: [output],
            constants: builder.constants, nodes: builder.nodes)
        try graph.validate()
        return graph
    }

    /// The residual stream entering the first block: the embedding rows, scaled.
    public static let hiddenName = "hidden"

    /// The only value a decode region reads back.
    public static let logitsName = "logits"

    /// The only value a prefill region reads back: the residual stream after
    /// every block and the final normalisation, one row per position.
    public static let normalisedName = "output_norm"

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
