/// A whole decode step as one `ComputeGraph`: embedding row in, logits out.
public enum DecodeGraph {
    /// `head`: the head's weights (or the tied embedding tensor), or `nil` to end the region at the normalisation and output the residual stream instead.
    public static func lower(
        of weights: ModelWeights, support: ArchitectureSupport, layerCount: Int,
        outputNorm: String, head: String?, tokenCount: Int = 1,
        isBidirectional: Bool = false,
        layerRange: Range<Int>? = nil,
        skipOutputNorm: Bool = false,
        flashDecodeSplits: Int? = nil,
        kvCacheIsQuantised: Bool = false,
        kvCacheIsTurboQuant: Bool = false,
        captureLayerInputs: [Int] = []
    ) throws(EngineError) -> ComputeGraph {
        let architecture = weights.architecture
        guard tokenCount >= 1 else {
            throw EngineError.invalidShape(dimensions: [tokenCount])
        }
        let range = layerRange ?? (0 ..< layerCount)
        let width = architecture.embeddingDimension
        let (rotarySpecs, layerRotaryIndex) = try RotaryTableSpec.resolve(
            architecture: architecture, support: support, layerCount: layerCount)
        let inputs = try inputValues(
            of: architecture, support: support, layerRange: range,
            rotarySpecs: rotarySpecs, tokenCount: tokenCount)
        var builder = DecodeGraphBuilder(
            tokenCount: tokenCount, inputs: inputs.map(\.name))

        var stream = Self.hiddenName
        let captureSet = Set(captureLayerInputs)
        var extraOutputs: [GraphValue] = []
        let pleByLayer: [Int: String] =
            if let ple = support.perLayerEmbedding {
                try PerLayerEmbeddings.emitGraphNodes(
                    into: &builder,
                    hidden: range.lowerBound == 0 ? Self.hiddenName : Self.perLayerInitialHiddenName,
                    config: ple, weights: weights, layerRange: range, tokenCount: tokenCount)
            } else {
                [:]
            }
        for index in range {
            if captureSet.contains(index) {
                let tapName = Self.layerInputName(index)
                try builder.emit(.identity, [stream], named: tapName, shape: [width, tokenCount])
                extraOutputs.append(
                    GraphValue(name: tapName, shape: try TensorShape([width, tokenCount]), dataType: .float32))
            }
            let geom =
                index < architecture.layerCount
                ? try architecture.attentionGeometry(atLayer: index) : nil
            let physicalIndex = architecture.physicalLayer(forLogical: index)
            let lowering = TransformerBlockLowering(
                index: index, names: try LayerTensorNames(layer: physicalIndex, in: weights),
                architecture: architecture, attentionScale: support.attentionScale,
                attentionSoftcap: support.attentionLogitSoftcap,
                isBidirectional: isBidirectional, layerGeometry: geom,
                slidingWindow: support.localWindow(ofLayer: index),
                ownsKV: support.ownsKV(atLayer: index),
                cacheLayer: support.kvCacheSlot(ofLayer: index, architecture: architecture),
                usesGemma4Attention: support.usesGemma4Attention,
                perLayerInputName: pleByLayer[index],
                flashDecodeSplits: flashDecodeSplits,
                kvCacheIsQuantised: kvCacheIsQuantised,
                kvCacheIsTurboQuant: kvCacheIsTurboQuant)
            stream = try lowering.emit(
                into: &builder, reading: stream,
                rotary: rotarySpecs[layerRotaryIndex[index]].tables, of: weights)
            if architecture.appliesLoopBoundaryNorm(afterLogicalLayer: index) {
                stream = try builder.emit(
                    .rmsNorm, [stream, builder.constant(try weights.view(of: outputNorm))],
                    named: "b\(index).loop_norm", shape: [width, tokenCount],
                    attributes: GraphAttributes(epsilon: architecture.normEpsilon))
            }
        }
        let output = try emitOutput(
            into: &builder, stream: stream, outputNorm: outputNorm, head: head,
            skipOutputNorm: skipOutputNorm, weights: weights)

        let kind = head == nil ? "prefill" : "decode"
        let graph = ComputeGraph(
            name: "\(kind).\(architecture.architecture).\(range.lowerBound)-\(range.upperBound)x\(width)@\(tokenCount)",
            inputs: inputs, outputs: [output] + extraOutputs,
            constants: builder.constants, nodes: builder.nodes)
        try graph.validate()
        return graph
    }

    private static func emitOutput(
        into builder: inout DecodeGraphBuilder, stream: String,
        outputNorm: String, head: String?, skipOutputNorm: Bool, weights: ModelWeights
    ) throws(EngineError) -> GraphValue {
        let architecture = weights.architecture
        let width = architecture.embeddingDimension
        let tokenCount = builder.tokenCount
        if skipOutputNorm {
            let finalName = try builder.emit(
                .identity, [stream], named: normalisedName, shape: [width, tokenCount])
            return GraphValue(
                name: finalName, shape: try TensorShape([width, tokenCount]), dataType: .float32)
        }
        let normalised = try builder.emit(
            .rmsNorm, [stream, builder.constant(try weights.view(of: outputNorm))],
            named: normalisedName, shape: [width, tokenCount],
            attributes: GraphAttributes(epsilon: architecture.normEpsilon))
        if let head {
            try builder.emit(
                .matmul, [normalised, builder.constant(try weights.view(of: head))],
                named: logitsName, shape: [architecture.vocabularySize, tokenCount],
                attributes: GraphAttributes(transposeRight: true))
            return GraphValue(
                name: logitsName,
                shape: try TensorShape([architecture.vocabularySize, tokenCount]),
                dataType: .float32)
        }
        return GraphValue(
            name: normalised, shape: try TensorShape([width, tokenCount]), dataType: .float32)
    }

    public static let hiddenName = "hidden"

    public static let logitsName = "logits"

    public static let normalisedName = "output_norm"

    public static let perLayerTokenInputName = "ple.tok"

    public static let perLayerInitialHiddenName = "ple.hidden0"

    public static func perLayerInputName(_ layer: Int) -> String { "ple.\(layer)" }

    public static func layerInputName(_ layer: Int) -> String { "layer_inp.\(layer)" }

    /// In the order a caller should allocate its inputs (standard single-rotary-table signature).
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

    /// Full input list including extra rotary tables and per-layer embedding inputs when present.
    public static func inputValues(
        of architecture: ArchitectureMetadata, support: ArchitectureSupport,
        layerRange: Range<Int>, rotarySpecs: [RotaryTableSpec], tokenCount: Int = 1
    ) throws(EngineError) -> [GraphValue] {
        func value(_ name: String, _ width: Int) throws(EngineError) -> GraphValue {
            GraphValue(
                name: name, shape: try TensorShape([width, tokenCount]), dataType: .float32)
        }
        var result = [try value(hiddenName, architecture.embeddingDimension)]
        for spec in rotarySpecs {
            result.append(try value(spec.queryCosineName, spec.queryWidth))
            result.append(try value(spec.querySineName, spec.queryWidth))
            result.append(try value(spec.keyCosineName, spec.keyWidth))
            result.append(try value(spec.keySineName, spec.keyWidth))
        }
        if let ple = support.perLayerEmbedding {
            result.append(try value(perLayerTokenInputName, ple.width * layerRange.count))
            if layerRange.lowerBound > 0 {
                result.append(try value(perLayerInitialHiddenName, architecture.embeddingDimension))
            }
        }
        return result
    }
}
