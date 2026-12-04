public import BasaltCore
public import Metal

/// Live multi-layer heterogeneous prefill helper that compiles a transformer model's dense feed-forward
/// sub-blocks (`ffn_norm → gate/up → silu/gelu*up → down → residual add`) onto the Apple Neural Engine
/// (`ANEGraphBackend`), while keeping stateful KV-cache attention on the Metal GPU, connected via
/// hardware `ANESharedEventPair` (`IOSurfaceSharedEvent ↔ MTLSharedEvent`) zero-copy buffers.
public final class ANEFeedForwardStage: Sendable {
    public let layerIndex: Int
    public let width: Int
    public let tokens: Int
    public let compiled: ANECompiledGraph
    private let bridge: HeterogeneousLayerBridge

    public init(
        layerIndex: Int, width: Int, tokens: Int,
        compiled: ANECompiledGraph, bridge: HeterogeneousLayerBridge
    ) {
        self.layerIndex = layerIndex
        self.width = width
        self.tokens = tokens
        self.compiled = compiled
        self.bridge = bridge
    }

    /// Runs `afterAttention` (`[width, tokens]` FP32 row-major) through the compiled ANE FFN stage
    /// synchronized with hardware `MTLSharedEvent`s (`producerQueue -> ANE -> consumerQueue`).
    public func execute(afterAttention: TensorView) throws(EngineError) -> MutableTensor {
        try bridge.executeHardwareOrdered(
            region: compiled, inputName: "x", outputName: "out",
            inputRowMajorF32: afterAttention, width: width, tokens: tokens)
    }

    /// Runs `afterAttention` (`[width, tokens]` FP32 row-major) directly through `ANECompiledGraph.execute`
    /// (synchronous direct-evaluate fast path) for benchmarking vs hardware shared events.
    public func executeDirect(afterAttention: TensorView) throws(EngineError) -> MutableTensor {
        var fp16 = MutableTensor(
            dataType: .float16, shape: try TensorShape([tokens, 1, width, 1]))
        let floats = try afterAttention.materialisedFloat32()
        fp16.withMutableSpan(of: Float16.self) { dst in
            for t in 0 ..< tokens {
                for c in 0 ..< width {
                    dst[c * tokens + t] = Float16(floats[t * width + c])
                }
            }
        }
        var outMap: [String: MutableTensor] = [
            "out": MutableTensor(dataType: .float16, shape: try TensorShape([tokens, 1, width, 1]))
        ]
        try compiled.execute(
            inputs: ["x": try fp16.view(named: "x")], outputs: &outMap, cache: nil)
        guard let outF16 = outMap["out"] else {
            throw EngineError.missingTensor(name: "out")
        }
        var outF32 = MutableTensor(dataType: .float32, shape: try TensorShape([width, tokens]))
        outF16.withSpan(of: Float16.self) { src in
            outF32.withMutableSpan(of: Float.self) { dst in
                for t in 0 ..< tokens {
                    for c in 0 ..< width {
                        dst[t * width + c] = Float(src[c * tokens + t])
                    }
                }
            }
        }
        return outF32
    }

    /// Compiles one dense transformer layer's FFN sub-block (`x + down(act(gate(norm(x))) * up(norm(x)))`)
    /// into an FP16/INT8 MIL region on `ane`.
    public static func compile(
        layer index: Int,
        weights: ModelWeights,
        tokens: Int,
        ane: ANEGraphBackend,
        bridge: HeterogeneousLayerBridge
    ) async throws(EngineError) -> ANEFeedForwardStage {
        let arch = weights.architecture
        let width = arch.embeddingDimension
        let ffn = arch.feedForwardDimension(atLayer: index)
        let names = try LayerTensorNames(layer: index, in: weights)
        let actOp: GraphOperation =
            switch arch.activation {
                case .silu: .silu
                case .gelu: .gelu
                case .geluTanh: .geluTanh
            }
        // ANE MIL channel-sequence layout: TensorShape is innermost-first -> [S, 1, C, 1] -> MIL [1, C, 1, S].
        let hiddenShape = try TensorShape([tokens, 1, width, 1])
        let ffnShape = try TensorShape([tokens, 1, ffn, 1])

        var constants: [String: TensorView] = [:]
        var nodes: [GraphNode] = []
        var normed = "x"
        if let gainName = names.feedForwardNorm {
            let gainView = try weights.view(of: gainName)
            constants["ffn_norm.w"] = try fp16Constant(gainView)
            nodes.append(
                GraphNode(
                    operation: .rmsNorm, inputs: ["x", "ffn_norm.w"],
                    output: GraphValue(name: "normed", shape: hiddenShape, dataType: .float16),
                    attributes: GraphAttributes(epsilon: arch.normEpsilon)))
            normed = "normed"
        }

        let gateW = try weights.view(of: names.gate)
        let upW = try weights.view(of: names.up)
        let downW = try weights.view(of: names.down)
        constants["gate.w"] = try aneWeightConstant(gateW)
        constants["up.w"] = try aneWeightConstant(upW)
        constants["down.w"] = try aneWeightConstant(downW)

        nodes.append(
            GraphNode(
                operation: .matmul, inputs: [normed, "gate.w"],
                output: GraphValue(name: "gate", shape: ffnShape, dataType: .float16),
                attributes: GraphAttributes(transposeRight: true)))
        nodes.append(
            GraphNode(
                operation: .matmul, inputs: [normed, "up.w"],
                output: GraphValue(name: "up", shape: ffnShape, dataType: .float16),
                attributes: GraphAttributes(transposeRight: true)))
        nodes.append(
            GraphNode(
                operation: actOp, inputs: ["gate"],
                output: GraphValue(name: "act", shape: ffnShape, dataType: .float16)))
        nodes.append(
            GraphNode(
                operation: .multiply, inputs: ["act", "up"],
                output: GraphValue(name: "gated", shape: ffnShape, dataType: .float16)))
        nodes.append(
            GraphNode(
                operation: .matmul, inputs: ["gated", "down.w"],
                output: GraphValue(name: "down", shape: hiddenShape, dataType: .float16),
                attributes: GraphAttributes(transposeRight: true)))
        nodes.append(
            GraphNode(
                operation: .add, inputs: ["x", "down"],
                output: GraphValue(name: "out", shape: hiddenShape, dataType: .float16)))

        let graph = ComputeGraph(
            name: "ane.ffn.blk\(index).\(width)x\(ffn)@\(tokens)",
            inputs: [GraphValue(name: "x", shape: hiddenShape, dataType: .float16)],
            outputs: [GraphValue(name: "out", shape: hiddenShape, dataType: .float16)],
            constants: constants, nodes: nodes)
        guard let compiled = try await ane.compile(graph) as? ANECompiledGraph else {
            throw EngineError.unsupportedOperation(
                backend: ANEGraphBackend.backendIdentifier.rawValue,
                operation: "ANEGraphBackend returned non-ANECompiledGraph")
        }
        return ANEFeedForwardStage(
            layerIndex: index, width: width, tokens: tokens, compiled: compiled, bridge: bridge)
    }

    private static func fp16Constant(_ view: TensorView) throws(EngineError) -> TensorView {
        if view.quantisation == .none(.float16) { return view }
        let floats = try view.materialisedFloat32()
        var fp16 = MutableTensor(dataType: .float16, shape: view.shape)
        fp16.withMutableSpan(of: Float16.self) { dst in
            for i in 0 ..< floats.count { dst[i] = Float16(floats[i]) }
        }
        return try fp16.view(named: view.descriptor.name)
    }

    private static func aneWeightConstant(_ view: TensorView) throws(EngineError) -> TensorView {
        switch view.quantisation {
            case .none(.float16), .none(.int8), .q8_0:
                return view
            default:
                return try fp16Constant(view)
        }
    }
}

/// Multi-layer ANE feed-forward offload conforming to `PrefillFeedForwardOffload`.
///
/// Compiles a chosen set of transformer layers (`layerRange`) onto the Apple Neural Engine using
/// `ANEFeedForwardStage` + `HeterogeneousLayerBridge` (`ANESharedEventPair` zero-copy hardware
/// synchronization) so `LanguageModel.prefillOffloads[tokens]` drives live heterogeneous
/// **Metal GPU attention + ANE FFN** prefill on real checkpoints.
public final class ANEMultiLayerPrefillOffload: PrefillFeedForwardOffload, Sendable {
    public let tokenCount: Int
    public let offloadedLayers: Set<Int>
    private let stages: [Int: ANEFeedForwardStage]

    private init(tokenCount: Int, stages: [Int: ANEFeedForwardStage]) {
        self.tokenCount = tokenCount
        self.stages = stages
        self.offloadedLayers = Set(stages.keys)
    }

    public static func compile(
        weights: ModelWeights,
        layerRange: Range<Int>,
        tokens: Int,
        ane: ANEGraphBackend,
        device: any MTLDevice
    ) async throws(EngineError) -> ANEMultiLayerPrefillOffload {
        guard let bridge = HeterogeneousLayerBridge(device: device) else {
            throw EngineError.unsupportedOperation(
                backend: ANEGraphBackend.backendIdentifier.rawValue,
                operation: "HeterogeneousLayerBridge unavailable on this device")
        }
        var stages: [Int: ANEFeedForwardStage] = [:]
        stages.reserveCapacity(layerRange.count)
        for idx in layerRange {
            stages[idx] = try await ANEFeedForwardStage.compile(
                layer: idx, weights: weights, tokens: tokens, ane: ane, bridge: bridge)
        }
        return ANEMultiLayerPrefillOffload(tokenCount: tokens, stages: stages)
    }

    public func executeFeedForward(
        layer: Int, afterAttention: TensorView
    ) throws(EngineError) -> MutableTensor? {
        guard let stage = stages[layer] else { return nil }
        return try stage.execute(afterAttention: afterAttention)
    }
}
