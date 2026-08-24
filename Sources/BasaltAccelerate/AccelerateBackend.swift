import BasaltCore
import CBasaltBNNS

/// BNNS: the fastest matrix multiply on this CPU that names no private symbol.
///
/// **Why this backend exists next to the coprocessor one.** It reaches the same
/// silicon. `BNNSMatMul` dispatches to the matrix unit underneath, so this is
/// the AMX path with Apple maintaining the kernel instead of a lifted opcode
/// table — and on a machine where the coprocessor has been removed and replaced
/// (M4 and later added SME), the same source keeps working while
/// ``AMXBackend/probe(calibration:)`` starts reporting unavailable. A package
/// that ships only the assembly version acquires a hardware expiry date.
///
/// **Why BNNS and not BLAS.** There is no fp16 GEMM in Accelerate's BLAS on this
/// build. `cblas_hgemm` is not deprecated or stubbed, it is *absent* — zero hits
/// in the exported symbol list — so `sgemm` is the only BLAS matrix multiply and
/// it is fp32 throughout. BNNS is therefore not a preference over `cblas`; it is
/// the only public fp16 route.
///
/// **What it does not do.** Normalisation, softmax, rotary embedding and
/// activation are absent from ``BackendCapabilities/supportedKinds``. BNNS has
/// layers for most of them, but they are `BNNSFilter` objects with a create,
/// apply and destroy lifecycle rather than direct calls, and a per-operation
/// backend that builds and tears down a filter around each elementwise pass
/// would spend more time in the framework than in the arithmetic. Nothing is
/// quantised here either: BNNS reads no ggml or MLX packing, and the dispatcher
/// routes the unpack elsewhere and hands the result back.
///
/// ### Concurrency
/// A value type holding only its capabilities, so `Sendable` implicitly. It
/// reports ``BackendCapabilities/preferredThreadCount`` of 1, which is about the
/// hardware and not about BNNS: the matrix unit it reaches is shared per cluster
/// and measured **0.42x aggregate throughput at eight threads**, so calling it
/// from several host threads makes it slower. BNNS chooses its own internal
/// parallelism, which is exactly the decision it is better placed to make.
public struct AccelerateBackend: ComputeBackend, ProbeableBackend {
    /// Matches the calibration entry already on file for this API.
    public static let backendIdentifier: BackendIdentifier = "cpu.bnns"

    public var identifier: BackendIdentifier { Self.backendIdentifier }
    public let capabilities: BackendCapabilities

    /// Weight packings this backend multiplies without an unpack pass first.
    ///
    /// Both dense, and both real: unlike every other precision pair here, BNNS
    /// genuinely has two kernels rather than one kernel and a conversion.
    static let denseSchemes: Set<QuantisationScheme> = [.none(.float16), .none(.float32)]

    init(calibration: CalibrationProfile) {
        let memory = HardwareProbe.physicalMemoryBytes
        capabilities = BackendCapabilities(
            supportedKinds: [.gemm, .gemv],
            supportedActivationTypes: [.float16, .float32],
            supportedQuantisations: Self.denseSchemes,
            // Ordinary memory, read in place; the machine is the limit.
            maxWorkingSetBytes: memory,
            maxAllocationBytes: memory,
            // Per cluster rather than per core, for the hardware's reason and
            // not the framework's: the matrix unit BNNS reaches is shared by a
            // cluster, so counting cores here would invite the 0.42x
            // configuration.
            execution: .perCluster(
                clusterCount: HardwareProbe.performanceClusterCount, unitsPerCluster: 1),
            preferredThreadCount: 1,
            affinity: .computeBound,
            performance: calibration[Self.backendIdentifier]
                ?? .unmeasured(
                    provenance: "no BNNS sweep taken through this backend; a controlled "
                        + "head-to-head on an idle machine is still to be run"))
    }

    /// Asks the framework, by multiplying a 1x1 matrix and checking the answer.
    ///
    /// Not a symbol test. `BNNSMatMul` is deprecated in favour of the
    /// `BNNSGraph` family, and the failure a deprecation eventually produces is
    /// an entry point that still links and quietly stops working — so the probe
    /// checks the *value*, not just the status. It costs microseconds and it
    /// runs once per constructed backend.
    ///
    /// - Complexity: O(1).
    public static func probe(calibration: CalibrationProfile) -> BackendAvailability {
        guard basalt_bnns_available() else {
            return .unavailable(
                reason: "BNNSMatMul did not return a correct 1x1 product on "
                    + "\(HardwareProbe.machineModel); it is deprecated in favour of the "
                    + "BNNSGraph APIs and may have been withdrawn in this build")
        }
        return .available(AccelerateBackend(calibration: calibration))
    }

    /// Declines weights this backend would otherwise be offered by mistake.
    ///
    /// ``BackendCapabilities/supports(_:)`` consults
    /// ``BackendCapabilities/supportedQuantisations`` only when the packing
    /// `isQuantised`, so a *dense* tensor of some other element type — bf16, or
    /// int8 — passes the gate on the activation type alone and reaches a kernel
    /// that has fp16 and fp32 and nothing else. Declining is cheaper than
    /// converting: a bf16 weight matrix widened to fp32 on every call would move
    /// twice the bytes for a precision nobody asked for, and the dispatcher has
    /// a backend that reads bf16 directly.
    ///
    /// - Complexity: O(1).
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

    // MARK: - Primitives this backend does not offer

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
