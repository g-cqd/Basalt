public import BasaltCore
import CBasaltBNNS

// The only public fp16 GEMM path: Accelerate's BLAS on this build has no `cblas_hgemm` at all (not deprecated, absent from the exported symbol list), so `sgemm` is fp32-only and BNNS is not a preference over cblas, it is the sole fp16 route.
//
// Normalisation/softmax/rotary/activation are absent because BNNS exposes them as `BNNSFilter` objects with a create/apply/destroy lifecycle, and building one per elementwise call would cost more than the arithmetic; nothing here is quantised either, since BNNS reads no ggml/MLX packing.
//
// Sendable (value type holding immutable capabilities and operand support). preferredThreadCount is 1 because the matrix unit BNNS reaches is shared per cluster and measured 0.42x aggregate throughput at eight threads; BNNS chooses its own internal parallelism instead.
public struct AccelerateBackend: ComputeBackend, ProbeableBackend {
    public static let backendIdentifier: BackendIdentifier = "cpu.bnns"

    // Matched precisions and probed fp32-activation/fp16-weight pairs read weights directly.
    static let denseSchemes: Set<QuantisationScheme> = [.none(.float16), .none(.float32)]

    public var identifier: BackendIdentifier { Self.backendIdentifier }
    public let capabilities: BackendCapabilities
    let supportsMixedOperands: Bool

    init(
        calibration: CalibrationProfile,
        supportsMixedOperands: Bool = basalt_bnns_mixed_available()
    ) {
        self.supportsMixedOperands = supportsMixedOperands
        let memory = HardwareProbe.physicalMemoryBytes
        capabilities = BackendCapabilities(
            supportedKinds: [.gemm, .gemv],
            supportedActivationTypes: [.float16, .float32],
            supportedQuantisations: Self.denseSchemes,
            maxWorkingSetBytes: memory,
            maxAllocationBytes: memory,
            execution: .perCluster(
                clusterCount: HardwareProbe.performanceClusterCount, unitsPerCluster: 1),
            preferredThreadCount: 1,
            affinity: .computeBound,
            performance: calibration[Self.backendIdentifier]
                ?? .unmeasured(
                    provenance: "no BNNS sweep taken through this backend; a controlled "
                        + "head-to-head on an idle machine is still to be run"))
    }

    // Checks the 1x1 product's value, not just linkage: `BNNSMatMul` is deprecated in favour of `BNNSGraph`, and a deprecated entry point can keep linking while quietly producing wrong answers.
    public static func probe(calibration: CalibrationProfile) -> BackendAvailability {
        guard basalt_bnns_available() else {
            return .unavailable(
                reason: "BNNSMatMul did not return a correct 1x1 product on "
                    + "\(HardwareProbe.machineModel); it is deprecated in favour of the "
                    + "BNNSGraph APIs and may have been withdrawn in this build")
        }
        return .available(AccelerateBackend(calibration: calibration))
    }

    // Dense non-fp16/fp32 weights (bf16, int8, …) would otherwise pass this gate on activation type alone, since `supportedQuantisations` is only consulted when the packing is quantised; declining here is cheaper than silently widening them to fp32.
    public func estimatedCost(of operation: OperationDescriptor) -> OperationCost? {
        guard Self.denseSchemes.contains(operation.weightQuantisation) else { return nil }
        guard capabilities.supports(operation) else { return nil }
        guard let seconds = capabilities.performance.estimatedSeconds(for: operation) else {
            return OperationCost(
                backend: identifier, estimatedSeconds: .infinity, isMeasured: false,
                affinity: capabilities.affinity)
        }
        return OperationCost(
            backend: identifier, estimatedSeconds: seconds, isMeasured: true,
            affinity: capabilities.affinity)
    }

    private func outOfScope(_ what: String) -> EngineError {
        .unsupportedOperation(backend: Self.backendIdentifier.rawValue, operation: what)
    }

    public func rmsNorm(
        _ request: NormalisationRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        throw outOfScope(request.descriptor.description)
    }

    public func softmax(
        _ request: SoftmaxRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        throw outOfScope(request.descriptor.description)
    }

    public func rotaryEmbedding(
        _ request: RotaryRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        throw outOfScope(request.descriptor.description)
    }

    public func activation(
        _ request: ActivationRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        throw outOfScope(request.descriptor.description)
    }

    public func dequantise(
        _ view: TensorView, into output: inout MutableTensor
    ) throws(EngineError) {
        throw outOfScope("dequantise \(view.quantisation)")
    }
}
