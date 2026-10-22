/// A whole decode step as one `ComputeGraph`: embedding row in, logits out.
public enum DecodeGraph {
    /// `head`: the head's weights (or the tied embedding tensor), or `nil` to end the region at the normalisation and output the residual stream instead.
    public static func lower(
        of weights: ModelWeights, support: ArchitectureSupport, layerCount: Int,
        outputNorm: String, head: String?, tokenCount: Int = 1
    ) throws(EngineError) -> ComputeGraph {
        let architecture = weights.architecture
        guard tokenCount >= 1 else {
            throw EngineError.invalidShape(dimensions: [tokenCount])
        }
        let width = architecture.embeddingDimension
        try refuseWhatARegionCannotYetCompute(architecture)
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
        for index in 0 ..< layerCount {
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

    /// A compiled region has no node for a recurrence, a half-turned head or a gated attention output, so a model
    /// with one is declined by name and runs through the per-operation path, which has all three.
    private static func refuseWhatARegionCannotYetCompute(
        _ architecture: ArchitectureMetadata
    ) throws(EngineError) {
        if architecture.hybrid != nil {
            throw EngineError.unsupportedArchitecture(
                feature: "linear attention in a compiled region",
                detail:
                    "a block of this model keeps a convolution history and a delta-rule state "
                    + "instead of keys and values, and a region has no node that rewrites state")
        }
        if architecture.ropeDimension != architecture.headDimension {
            throw EngineError.unsupportedArchitecture(
                feature: "partial RoPE in a compiled region",
                detail:
                    "the rotation node turns the whole head, and this model turns "
                    + "\(architecture.ropeDimension) of \(architecture.headDimension) elements")
        }
        if architecture.attentionOutputGate {
            throw EngineError.unsupportedArchitecture(
                feature: "a gated attention output in a compiled region",
                detail: "the query projection is twice as wide and its second half gates the output")
        }
    }

    public static let hiddenName = "hidden"

    public static let logitsName = "logits"

    public static let normalisedName = "output_norm"

    /// In the order a caller should allocate its inputs.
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
            try value(tables.keySine, keyWidth)
        ]
    }
}
