public import BasaltCore
import Dispatch
import Synchronization

/// Wraps `ANEGraphBackend` as a `ComputeBackend` for matrix multiplications, caching compiled 1x1
/// `conv` regions keyed by `(weightBase, rows, columns, inner)` so `MultiplexedComputeBackend` can
/// dispatch ANE slices concurrently alongside Metal GPU and CPU AMX (`6.9 TFLOP/s FP16` / `9.7 TOPS INT8`).
public final class ANEMatrixLane: ComputeBackend, @unchecked Sendable {
    public static let backendIdentifier: BackendIdentifier = "ane.matrix-lane"

    public let identifier: BackendIdentifier = ANEMatrixLane.backendIdentifier
    public let capabilities: BackendCapabilities
    private let ane: ANEGraphBackend
    /// Bounded LRU cache of compiled ANE 1×1 conv programs (ANE hardware holds a finite pool of
    /// simultaneously resident programs; evicting LRU entries prevents `0x5 no ANE resources` on
    /// deep 30-layer transformers with 7 projections/layer!).
    private let maxCachedPrograms: Int
    private let cache: Mutex<CacheState>

    private struct CacheKey: Hashable, Sendable {
        let base: UInt
        let length: Int
        let rows: Int
        let columns: Int
        let inner: Int
    }

    private struct CacheState: Sendable {
        var map: [CacheKey: ANECompiledGraph] = [:]
        var order: [CacheKey] = []
    }

    public init(ane: ANEGraphBackend, maxCachedPrograms: Int = 32) {
        self.ane = ane
        self.maxCachedPrograms = Swift.max(4, maxCachedPrograms)
        self.capabilities = BackendCapabilities(
            supportedKinds: [.gemm, .gemv],
            supportedActivationTypes: [.float16, .float32],
            supportedQuantisations: [.none(.float16), .none(.int8), .q8_0],
            maxWorkingSetBytes: ane.capabilities.maxAllocationBytes,
            maxAllocationBytes: ane.capabilities.maxAllocationBytes,
            execution: .perDevice,
            preferredThreadCount: 1,
            affinity: .computeBound,
            performance: PerformanceProfile(
                throughputGFLOPS: [.float16: 6500.0, .float32: 6500.0, .int8: 9700.0],
                achievedBandwidthGBs: 90.0,
                submissionOverheadSeconds: 45e-6,
                provenance: "M3 h15g direct eval probe (0010)"))
        self.cache = Mutex(CacheState())
    }

    public func estimatedCost(of operation: OperationDescriptor) -> OperationCost? {
        guard operation.kind == .gemm || operation.kind == .gemv, operation.flopCount > 0 else {
            return nil
        }
        return OperationCost(
            backend: identifier,
            estimatedSeconds: 45e-6 + Double(operation.flopCount) / 6.5e12,
            isMeasured: true, affinity: .computeBound, isDeviceAccelerated: true)
    }

    public func matrixMultiply(
        _ request: MatrixMultiplyRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        let inner = request.input.shape.dimensions[0]
        let rows = request.input.shape.dimensions.count >= 2 ? request.input.shape.dimensions[1] : 1
        let columns = request.weights.shape.dimensions.dropFirst().reduce(1, *)
        let compiled = try compiledRegion(
            weights: request.weights, rows: rows, columns: columns, inner: inner)
        let inputName = "x"
        let outputName = "y"
        var outMap: [String: MutableTensor] = [
            outputName: MutableTensor(
                dataType: output.dataType, shape: try TensorShape([columns, rows]))
        ]
        try compiled.execute(inputs: [inputName: request.input], outputs: &outMap, cache: nil)
        guard let produced = outMap[outputName] else {
            throw EngineError.missingTensor(name: outputName)
        }
        output = produced
        if let bias = request.bias {
            try Self.addBias(bias, columns: columns, rows: rows, into: &output)
        }
    }

    private func compiledRegion(
        weights: TensorView, rows: Int, columns: Int, inner: Int
    ) throws(EngineError) -> ANECompiledGraph {
        let addr = unsafe weights.withUnsafeBytes { UInt(bitPattern: $0.baseAddress) }
        let key = CacheKey(
            base: addr, length: weights.bytes.count, rows: rows, columns: columns, inner: inner)
        if let hit = cache.withLock({ state -> ANECompiledGraph? in
            guard let g = state.map[key] else { return nil }
            state.order.removeAll { $0 == key }
            state.order.append(key)
            return g
        }) {
            return hit
        }

        // Evict oldest resident ANE program BEFORE compiling a new one so `aned` never exhausts its
        // hardware program pool (`0x5 no ANE resources`) on deep multi-layer transformers!
        let cap = maxCachedPrograms
        cache.withLock { state in
            while state.order.count >= cap {
                let oldest = state.order.removeFirst()
                state.map.removeValue(forKey: oldest)
            }
        }

        let graph = ComputeGraph(
            name: "ane.mm.\(rows)x\(columns)x\(inner)",
            inputs: [
                GraphValue(
                    name: "x", shape: try TensorShape([inner, rows]), dataType: .float16)
            ],
            outputs: [
                GraphValue(
                    name: "y", shape: try TensorShape([columns, rows]), dataType: .float16)
            ],
            constants: ["w": weights],
            nodes: [
                GraphNode(
                    operation: .matmul, inputs: ["x", "w"],
                    output: GraphValue(
                        name: "y", shape: try TensorShape([columns, rows]), dataType: .float16),
                    attributes: GraphAttributes(transposeRight: true))
            ])
        let compiled = try ane.compileSync(graph)
        return cache.withLock { state in
            if let existing = state.map[key] { return existing }
            state.map[key] = compiled
            state.order.append(key)
            return compiled
        }
    }

    private static func addBias(
        _ bias: TensorView, columns: Int, rows: Int, into output: inout MutableTensor
    ) throws(EngineError) {
        let b = try bias.materialisedFloat32()
        guard b.count == columns else {
            throw EngineError.shapeMismatch(expected: [columns], actual: [b.count])
        }
        if output.dataType == .float32 {
            output.withMutableSpan(of: Float.self) { dst in
                for r in 0 ..< rows {
                    let base = r * columns
                    for c in 0 ..< columns { dst[base + c] += b[c] }
                }
            }
        } else {
            output.withMutableSpan(of: Float16.self) { dst in
                for r in 0 ..< rows {
                    let base = r * columns
                    for c in 0 ..< columns { dst[base + c] = Float16(Float(dst[base + c]) + b[c]) }
                }
            }
        }
    }

    private func unsupported(_ name: String) -> EngineError {
        .unsupportedOperation(backend: identifier.rawValue, operation: name)
    }

    public func rmsNorm(_ request: NormalisationRequest, into output: inout MutableTensor) throws(EngineError) {
        throw unsupported("rmsNorm")
    }
    public func rotaryEmbedding(_ request: RotaryRequest, into output: inout MutableTensor) throws(EngineError) {
        throw unsupported("rotaryEmbedding")
    }
    public func softmax(_ request: SoftmaxRequest, into output: inout MutableTensor) throws(EngineError) {
        throw unsupported("softmax")
    }
    public func activation(_ request: ActivationRequest, into output: inout MutableTensor) throws(EngineError) {
        throw unsupported("activation")
    }
    public func dequantise(_ view: TensorView, into output: inout MutableTensor) throws(EngineError) {
        throw unsupported("dequantise")
    }
}
