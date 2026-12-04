import Dispatch

/// Heterogeneous multi-accelerator backend multiplexer (**CPU AMX + Metal GPU + Apple Neural Engine**).
///
/// Apple Silicon packs three physically independent matrix compute fabrics on one unified-memory SoC:
/// - **ANE (`h15g` on M3):** ~6.9 TFLOP/s FP16, **9.7+ TOPS INT8** (separate DMA & SRAM, low power)
/// - **Metal GPU (`g15g` on M3):** ~2.9–3.4 TFLOP/s FP16/packed GEMM, ~90 GB/s DRAM bandwidth
/// - **CPU AMX (4 P-cores on M3):** ~1.7 TFLOP/s FP16, ~2.53 TIOP/s INT8
///
/// A single-backend dispatcher leaves >75% of the chip's silicon compute idle during prefill GEMMs.
/// `MultiplexedComputeBackend` partitions the output columns `N` (or independent sub-graphs) across
/// up to three live `ComputeBackend` / `GraphBackend` participants proportionally to their calibrated
/// throughput ratios, launches all participants concurrently onto separate hardware queues, and
/// gathers their disjoint output column slices into the final `MutableTensor`.
public struct MultiplexedComputeBackend: ComputeBackend, Sendable {
    public static let backendIdentifier: BackendIdentifier = "multiplexed.cpu+gpu+ane"

    /// One hardware participant in the multiplexer and its relative compute share (higher = more columns).
    public struct Lane: Sendable {
        public let backend: any ComputeBackend
        public let weightShare: Double
        /// Minimum column alignment required by this accelerator (e.g. 64 for ANE/Metal tiles, 16 for AMX).
        public let columnAlignment: Int

        public init(
            backend: any ComputeBackend, weightShare: Double, columnAlignment: Int = 64
        ) {
            self.backend = backend
            self.weightShare = Swift.max(weightShare, 0.0)
            self.columnAlignment = Swift.max(columnAlignment, 1)
        }
    }

    public let identifier: BackendIdentifier
    public let capabilities: BackendCapabilities
    public let lanes: [Lane]
    /// Minimum `(rows * columns * inner)` FLOPs/2 product before multiplexing pays off over single-lane dispatch.
    public let minimumWorkThreshold: Int

    public init(
        lanes: [Lane],
        minimumWorkThreshold: Int = 64 * 256 * 256,
        identifier: BackendIdentifier = MultiplexedComputeBackend.backendIdentifier
    ) throws(EngineError) {
        let active = lanes.filter { $0.weightShare > 0 }
        guard !active.isEmpty else {
            throw EngineError.unsupportedOperation(
                backend: identifier.rawValue, operation: "multiplexer requires at least one lane")
        }
        self.identifier = identifier
        self.lanes = active
        self.minimumWorkThreshold = minimumWorkThreshold
        self.capabilities = Self.mergedCapabilities(of: active)
    }

    /// Computes a deterministic, aligned column partition `[Range<Int>]` across `lanes` for `columns` outputs.
    public func partitionColumns(_ columns: Int) -> [(lane: Lane, range: Range<Int>)] {
        guard columns > 0 else { return [] }
        if lanes.count == 1 { return [(lanes[0], 0 ..< columns)] }
        let totalShare = lanes.reduce(0.0) { $0 + $1.weightShare }
        guard totalShare > 0 else { return [(lanes[0], 0 ..< columns)] }

        var slices: [(lane: Lane, range: Range<Int>)] = []
        slices.reserveCapacity(lanes.count)
        var cursor = 0
        for (idx, lane) in lanes.enumerated() {
            let remaining = columns - cursor
            guard remaining > 0 else { break }
            if idx == lanes.count - 1 {
                slices.append((lane, cursor ..< columns))
                cursor = columns
            } else {
                let raw = Int((Double(columns) * (lane.weightShare / totalShare)).rounded())
                let align = lane.columnAlignment
                let aligned = Swift.min(remaining, (raw / align) * align)
                if aligned > 0 {
                    slices.append((lane, cursor ..< (cursor + aligned)))
                    cursor += aligned
                }
            }
        }
        if slices.isEmpty { return [(lanes[0], 0 ..< columns)] }
        return slices
    }

    public func estimatedCost(of operation: OperationDescriptor) -> OperationCost? {
        guard operation.kind == .gemm || operation.kind == .gemv else {
            return lanes[0].backend.estimatedCost(of: operation)
        }
        // Only claim GEMMs large enough for column-split multiplexing to pay off, and only when
        // every lane accepts the exact `(activationType, weightQuantisation)` operand pair!
        guard operation.rows > 1,
            operation.rows * operation.columns * operation.inner >= minimumWorkThreshold
        else { return nil }
        let estimates = lanes.compactMap { $0.backend.estimatedCost(of: operation) }
        guard estimates.count == lanes.count else { return nil }
        // Parallel execution time ≈ 1 / sum(1 / t_i).
        let combinedRate = estimates.reduce(0.0) { total, est in
            est.estimatedSeconds.isFinite && est.estimatedSeconds > 0
                ? total + (1.0 / est.estimatedSeconds) : total
        }
        guard combinedRate > 0 else { return estimates[0] }
        return OperationCost(
            backend: identifier, estimatedSeconds: 1.0 / combinedRate, isMeasured: true,
            affinity: .computeBound, isDeviceAccelerated: true)
    }

    private struct LaneJob: Sendable {
        let lane: Lane
        let range: Range<Int>
        let req: MatrixMultiplyRequest
        let out: MutableTensor
    }

    public func matrixMultiply(
        _ request: MatrixMultiplyRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        let rows = request.input.shape.dimensions.count >= 2 ? request.input.shape.dimensions[1] : 1
        let inner = request.input.shape.dimensions[0]
        let columns = request.weights.shape.dimensions.dropFirst().reduce(1, *)

        // Below threshold or single lane: forward directly to primary lane with zero copy/sync overhead.
        guard lanes.count > 1, rows * columns * inner >= minimumWorkThreshold else {
            try lanes[0].backend.matrixMultiply(request, into: &output)
            return
        }

        let slices = partitionColumns(columns)
        guard slices.count > 1 else {
            try slices[0].lane.backend.matrixMultiply(request, into: &output)
            return
        }

        let inputView = request.input
        let weightsView = request.weights
        let biasView = request.bias
        let outputType = output.dataType

        // Prepare per-lane sliced requests & disjoint output buffers before parallel fan-out.
        var laneJobs: [LaneJob] = []
        laneJobs.reserveCapacity(slices.count)
        for (lane, range) in slices {
            let wSlice = try weightsView.rows(range)
            let bSlice: TensorView? =
                if let biasView {
                    try biasView.rows(range)
                } else {
                    nil
                }
            let subReq = try MatrixMultiplyRequest(input: inputView, weights: wSlice, bias: bSlice)
            let subOut = MutableTensor(dataType: outputType, shape: subReq.outputShape)
            laneJobs.append(LaneJob(lane: lane, range: range, req: subReq, out: subOut))
        }

        // Fan out all hardware lanes concurrently (GPU + CPU AMX + ANE in parallel on unified RAM!).
        let jobs = laneJobs
        let count = jobs.count
        let results = ManagedSliceBox(count: count)
        DispatchQueue.concurrentPerform(iterations: count) { idx in
            let job = jobs[idx]
            var localOut = job.out
            do throws(EngineError) {
                try job.lane.backend.matrixMultiply(job.req, into: &localOut)
                results.store(.success(localOut), at: idx)
            } catch {
                results.store(.failure(error), at: idx)
            }
        }

        // Gather each lane's contiguous column slice `[sliceCols, rows]` into `[columns, rows]`.
        // If a secondary lane fails transiently (e.g. ANE daemon resource exhaustion `0x5`), fail
        // open cleanly by recomputing only that slice on the fallback lane rather than failing!
        var completed: [(range: Range<Int>, tensor: MutableTensor)] = []
        completed.reserveCapacity(count)
        let fallbackLane = lanes.last?.backend
        for idx in 0 ..< count {
            let tensor: MutableTensor
            switch results.load(at: idx) {
                case .success(let produced):
                    tensor = produced
                case .failure(let err):
                    guard let fallback = fallbackLane,
                        fallback.identifier != laneJobs[idx].lane.backend.identifier
                    else { throw err }
                    var retryOut = laneJobs[idx].out
                    try fallback.matrixMultiply(laneJobs[idx].req, into: &retryOut)
                    tensor = retryOut
            }
            completed.append((laneJobs[idx].range, tensor))
        }
        try Self.gatherColumns(completed, totalColumns: columns, rows: rows, into: &output)
    }

    private static func gatherColumns(
        _ parts: [(range: Range<Int>, tensor: MutableTensor)], totalColumns: Int, rows: Int,
        into output: inout MutableTensor
    ) throws(EngineError) {
        let elemBytes = output.dataType.byteCount(forElements: 1)
        let rowStrideBytes = totalColumns * elemBytes
        unsafe output.withUnsafeMutableBytes { dstRaw in
            guard let dstBase = dstRaw.baseAddress else { return }
            for (range, part) in parts {
                let sliceBytes = range.count * elemBytes
                let colOffsetBytes = range.lowerBound * elemBytes
                unsafe part.withUnsafeBytes { srcRaw in
                    guard let srcBase = srcRaw.baseAddress else { return }
                    for r in 0 ..< rows {
                        let dstPtr = unsafe dstBase.advanced(by: r * rowStrideBytes + colOffsetBytes)
                        let srcPtr = unsafe srcBase.advanced(by: r * sliceBytes)
                        unsafe dstPtr.copyMemory(from: srcPtr, byteCount: sliceBytes)
                    }
                }
            }
        }
    }

    private static func mergedCapabilities(of lanes: [Lane]) -> BackendCapabilities {
        let primary = lanes[0].backend.capabilities
        var quants = primary.supportedQuantisations
        var actTypes = primary.supportedActivationTypes
        for lane in lanes.dropFirst() {
            quants.formIntersection(lane.backend.capabilities.supportedQuantisations)
            actTypes.formIntersection(lane.backend.capabilities.supportedActivationTypes)
        }
        return BackendCapabilities(
            supportedKinds: [.gemm],
            supportedActivationTypes: actTypes.isEmpty ? primary.supportedActivationTypes : actTypes,
            supportedQuantisations: quants.isEmpty ? primary.supportedQuantisations : quants,
            maxWorkingSetBytes: lanes.map(\.backend.capabilities.maxWorkingSetBytes).min()
                ?? primary.maxWorkingSetBytes,
            maxAllocationBytes: lanes.map(\.backend.capabilities.maxAllocationBytes).min()
                ?? primary.maxAllocationBytes,
            execution: .perDevice,
            preferredThreadCount: lanes.count,
            affinity: .computeBound,
            performance: primary.performance)
    }

    // Forward elementwise / attention / norm / dequant ops to the primary lane (GPU).
    public func rmsNorm(_ request: NormalisationRequest, into output: inout MutableTensor) throws(EngineError) {
        try lanes[0].backend.rmsNorm(request, into: &output)
    }

    public func rotaryEmbedding(_ request: RotaryRequest, into output: inout MutableTensor) throws(EngineError) {
        try lanes[0].backend.rotaryEmbedding(request, into: &output)
    }

    public func softmax(_ request: SoftmaxRequest, into output: inout MutableTensor) throws(EngineError) {
        try lanes[0].backend.softmax(request, into: &output)
    }

    public func activation(_ request: ActivationRequest, into output: inout MutableTensor) throws(EngineError) {
        try lanes[0].backend.activation(request, into: &output)
    }

    public func dequantise(_ view: TensorView, into output: inout MutableTensor) throws(EngineError) {
        try lanes[0].backend.dequantise(view, into: &output)
    }
}

/// Lock-free disjoint-slot result collector for `DispatchQueue.concurrentPerform` (each worker writes its unique index `idx`).
private final class ManagedSliceBox: @unchecked Sendable {
    private var slots: [Result<MutableTensor, EngineError>?]

    init(count: Int) {
        self.slots = Array(repeating: nil, count: count)
    }

    func store(_ result: Result<MutableTensor, EngineError>, at index: Int) {
        slots[index] = result
    }

    func load(at index: Int) -> Result<MutableTensor, EngineError> {
        slots[index] ?? .failure(.unsupportedOperation(backend: "multiplexer", operation: "missing slot \(index)"))
    }
}
