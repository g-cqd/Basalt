public import BasaltCore
import CBasaltANE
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

    /// Shared direct-execute helper for `[width, tokens]` row-major FP32 -> ANE `[tokens, 1, width, 1]` FP16
    /// -> `[width, tokens]` row-major FP32, using ARM64 NEON 8×8 vectorized boundary transposes.
    static func executeDirectRowMajor(
        compiled: ANECompiledGraph,
        inputName: String,
        outputName: String,
        floats: [Float],
        width: Int,
        tokens: Int
    ) throws(EngineError) -> [Float] {
        var fp16 = MutableTensor(
            dataType: .float16, shape: try TensorShape([tokens, 1, width, 1]))
        unsafe fp16.withUnsafeMutableBytes { dstRaw in
            floats.withUnsafeBufferPointer { srcBuf in
                guard let srcPtr = srcBuf.baseAddress,
                    let dstPtr = unsafe dstRaw.baseAddress?.assumingMemoryBound(to: UInt16.self)
                else { return }
                unsafe basalt_ane_neon_f32_to_f16_transpose(
                    srcPtr, dstPtr, Int32(width), Int32(tokens))
            }
        }
        var outMap: [String: MutableTensor] = [
            outputName: MutableTensor(
                dataType: .float16, shape: try TensorShape([tokens, 1, width, 1]))
        ]
        try compiled.execute(
            inputs: [inputName: try fp16.view(named: inputName)], outputs: &outMap, cache: nil)
        guard let outF16 = outMap[outputName] else {
            throw EngineError.missingTensor(name: outputName)
        }
        var outF32 = [Float](repeating: 0, count: width * tokens)
        unsafe outF16.bytes.withUnsafeBytes { srcRaw in
            outF32.withUnsafeMutableBufferPointer { dstBuf in
                guard let srcPtr = unsafe srcRaw.baseAddress?.assumingMemoryBound(to: UInt16.self),
                    let dstPtr = dstBuf.baseAddress
                else { return }
                unsafe basalt_ane_neon_f16_to_f32_transpose(
                    srcPtr, dstPtr, Int32(width), Int32(tokens))
            }
        }
        return outF32
    }

    struct FFNBlockSpec {
        let name: String
        let width: Int
        let ffnChannels: Int
        let tokens: Int
        let activation: ActivationFunction
        let normEpsilon: Float
        let normGain: TensorView?
        let gateWeight: TensorView
        let upWeight: TensorView
        let downWeight: TensorView
        let includeResidualAdd: Bool
        let outputName: String

        init(
            name: String, width: Int, ffnChannels: Int, tokens: Int,
            arch: ArchitectureMetadata, normGain: TensorView?,
            weights: (gate: TensorView, up: TensorView, down: TensorView),
            includeResidualAdd: Bool, outputName: String
        ) {
            self.name = name
            self.width = width
            self.ffnChannels = ffnChannels
            self.tokens = tokens
            self.activation = arch.activation
            self.normEpsilon = arch.normEpsilon
            self.normGain = normGain
            self.gateWeight = weights.gate
            self.upWeight = weights.up
            self.downWeight = weights.down
            self.includeResidualAdd = includeResidualAdd
            self.outputName = outputName
        }
    }

    /// Builds a Gated-MLP ANE `ComputeGraph` (`[norm ->] gate/up -> act * up -> down [-> + x]`).
    static func buildFFNComputeGraph(_ spec: FFNBlockSpec) throws(EngineError) -> ComputeGraph {
        let actOp: GraphOperation =
            switch spec.activation {
                case .silu: .silu
                case .gelu: .gelu
                case .geluTanh: .geluTanh
            }
        let hiddenShape = try TensorShape([spec.tokens, 1, spec.width, 1])
        let ffnShape = try TensorShape([spec.tokens, 1, spec.ffnChannels, 1])
        var constants: [String: TensorView] = [
            "gate.w": spec.gateWeight, "up.w": spec.upWeight, "down.w": spec.downWeight
        ]
        var nodes: [GraphNode] = []
        var normedName = "x"
        if let gain = spec.normGain {
            constants["ffn_norm.w"] = try fp16Constant(gain)
            nodes.append(
                GraphNode(
                    operation: .rmsNorm, inputs: ["x", "ffn_norm.w"],
                    output: GraphValue(name: "normed", shape: hiddenShape, dataType: .float16),
                    attributes: GraphAttributes(epsilon: spec.normEpsilon)))
            normedName = "normed"
        }
        nodes.append(
            GraphNode(
                operation: .matmul, inputs: [normedName, "gate.w"],
                output: GraphValue(name: "gate", shape: ffnShape, dataType: .float16),
                attributes: GraphAttributes(transposeRight: true)))
        nodes.append(
            GraphNode(
                operation: .matmul, inputs: [normedName, "up.w"],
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
        let downOutput = spec.includeResidualAdd ? "down" : spec.outputName
        nodes.append(
            GraphNode(
                operation: .matmul, inputs: ["gated", "down.w"],
                output: GraphValue(name: downOutput, shape: hiddenShape, dataType: .float16),
                attributes: GraphAttributes(transposeRight: true)))
        if spec.includeResidualAdd {
            nodes.append(
                GraphNode(
                    operation: .add, inputs: ["x", "down"],
                    output: GraphValue(
                        name: spec.outputName, shape: hiddenShape, dataType: .float16)))
        }
        return ComputeGraph(
            name: spec.name,
            inputs: [GraphValue(name: "x", shape: hiddenShape, dataType: .float16)],
            outputs: [GraphValue(name: spec.outputName, shape: hiddenShape, dataType: .float16)],
            constants: constants, nodes: nodes)
    }

    /// Runs `afterAttention` (`[width, tokens]` FP32 row-major) directly through `ANECompiledGraph.execute`
    /// (synchronous direct-evaluate fast path) for benchmarking vs hardware shared events.
    public func executeDirect(afterAttention: TensorView) throws(EngineError) -> MutableTensor {
        let floats = try afterAttention.materialisedFloat32()
        let outFloats = try Self.executeDirectRowMajor(
            compiled: compiled, inputName: "x", outputName: "out",
            floats: floats, width: width, tokens: tokens)
        return try RHTStateCodec.makeFloatTensor(outFloats, shape: [width, tokens])
    }

    static func compileANEGraph(
        _ graph: ComputeGraph, on ane: ANEGraphBackend
    ) async throws(EngineError) -> ANECompiledGraph {
        guard let compiled = try await ane.compile(graph) as? ANECompiledGraph else {
            throw EngineError.unsupportedOperation(
                backend: ANEGraphBackend.backendIdentifier.rawValue,
                operation: "ANEGraphBackend returned non-ANECompiledGraph")
        }
        return compiled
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
        let normGain = try names.feedForwardNorm.map { (name) throws(EngineError) in
            try weights.view(of: name)
        }
        let gateW = try weights.view(of: names.gate)
        let upW = try weights.view(of: names.up)
        let downW = try weights.view(of: names.down)
        let graph = try buildFFNComputeGraph(
            FFNBlockSpec(
                name: "ane.ffn.blk\(index).\(width)x\(ffn)@\(tokens)",
                width: width, ffnChannels: ffn, tokens: tokens,
                arch: arch, normGain: normGain,
                weights: (
                    try aneWeightConstant(gateW), try aneWeightConstant(upW),
                    try aneWeightConstant(downW)
                ),
                includeResidualAdd: true, outputName: "out"))
        let compiled = try await compileANEGraph(graph, on: ane)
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
    static func compileLayerMap<Stage>(
        _ layerRange: Range<Int>,
        build: (Int) async throws(EngineError) -> Stage
    ) async throws(EngineError) -> [Int: Stage] {
        var stages: [Int: Stage] = [:]
        stages.reserveCapacity(layerRange.count)
        for idx in layerRange {
            stages[idx] = try await build(idx)
        }
        return stages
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
        let stages = try await ANEFeedForwardStage.compileLayerMap(layerRange) { (idx) async throws(EngineError) in
            try await ANEFeedForwardStage.compile(
                layer: idx, weights: weights, tokens: tokens, ane: ane, bridge: bridge)
        }
        return ANEMultiLayerPrefillOffload(tokenCount: tokens, stages: stages)
    }

    public func executeFeedForward(
        layer: Int, afterAttention: TensorView
    ) throws(EngineError) -> MutableTensor? {
        try stages[layer]?.execute(afterAttention: afterAttention)
    }
}
