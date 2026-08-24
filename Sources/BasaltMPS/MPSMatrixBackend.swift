import BasaltCore
import Metal
import MetalPerformanceShaders

/// `MPSMatrixMultiplication`: Apple's own GEMM on the GPU, at both precisions.
///
/// **What this backend is for.** It is the public, maintained, driver-tuned
/// version of the kernel ``BasaltMetal`` hand-writes, and it exists next to that
/// one so the dispatcher can choose between them on evidence rather than on
/// anybody's opinion about who writes better shaders. It also carries something
/// the hand-written path does not: `transposeRight`, so the weight layout this
/// engine stores — `n` rows of `k` — is consumed directly by a BLAS-shaped
/// kernel with nothing moved in memory.
///
/// **The precision arrangement, verified rather than assumed.** fp16 operands
/// with an fp32 result matrix is accepted and accumulates in fp32: summing 4095
/// ones through it returns exactly `4095.0`, which fp16 cannot represent. So the
/// fast precision costs nothing at the output, and this backend never hands back
/// a result narrower than the ``MutableTensor`` it was given.
///
/// **What it does not do.** Normalisation, softmax, rotary embedding and
/// activation are absent from ``BackendCapabilities/supportedKinds``: MPS has
/// kernels for some of them, but a per-operation GPU backend pays a submission
/// floor per dispatch whatever the shape, and adding four round trips per layer
/// to save arithmetic that was never the bottleneck is the wrong trade. Nothing
/// quantised either — MPS reads no ggml or MLX packing, and the dispatcher routes
/// the unpack to a backend that does.
///
/// ### Concurrency
/// `Sendable` over ``MPSContext``. Every buffer except the cached weight wraps is
/// created and released inside one synchronous call.
/// ``BackendCapabilities/preferredThreadCount`` is 1 because the device has one
/// queue: extra host threads add submissions, not throughput.
public struct MPSMatrixBackend: ComputeBackend, ProbeableBackend {
    /// Matches the calibration entry already on file for this API.
    public static let backendIdentifier: BackendIdentifier = "gpu.mps"

    public var identifier: BackendIdentifier { Self.backendIdentifier }
    public let capabilities: BackendCapabilities

    let context: MPSContext

    /// Weight packings this backend multiplies directly.
    static let denseSchemes: Set<QuantisationScheme> = [.none(.float16), .none(.float32)]

    init(context: MPSContext, calibration: CalibrationProfile) {
        self.context = context
        capabilities = BackendCapabilities(
            supportedKinds: [.gemm, .gemv],
            supportedActivationTypes: [.float16, .float32],
            supportedQuantisations: Self.denseSchemes,
            // Read from the device rather than assumed, and the two really do
            // differ: 13.00 GiB resident against 8.888 GiB in one allocation on
            // the machine this was written for.
            maxWorkingSetBytes: context.workingSetBytes,
            maxAllocationBytes: context.allocationBytes,
            execution: .perDevice,
            preferredThreadCount: 1,
            // Compute-bound, unlike ``BasaltMetal``: this backend carries a GEMM
            // and nothing decode-shaped that a quantised kernel would win, so
            // claiming balance would be claiming a strength it does not have.
            affinity: .computeBound,
            performance: calibration[Self.backendIdentifier]
                ?? .unmeasured(
                    provenance: "no MPS sweep taken through this backend; a controlled "
                        + "head-to-head on an idle machine is still to be run"))
    }

    /// Asks the system for a device.
    ///
    /// Returns ``BackendAvailability/unavailable(reason:)`` naming what was
    /// checked and never traps, so a headless build machine and a VM without a
    /// GPU are both diagnosable from the string alone. MPS itself needs no
    /// separate check: it ships with every macOS that has Metal, and the kernel
    /// object's initialiser is nullable, which
    /// ``MPSMatrixBackend/matrixMultiply(_:into:)`` handles.
    ///
    /// - Complexity: O(1).
    public static func probe(calibration: CalibrationProfile) -> BackendAvailability {
        switch MPSContext.make() {
        case .success(let context):
            guard MPSSupportsMTLDevice(context.device) else {
                return .unavailable(
                    reason: "MPSSupportsMTLDevice is false for \(context.device.name)")
            }
            return .available(MPSMatrixBackend(context: context, calibration: calibration))
        case .failure(let reason):
            return .unavailable(reason: reason)
        }
    }

    /// Declines dense weights of an element type this kernel has no case for.
    ///
    /// ``BackendCapabilities/supports(_:)`` consults
    /// ``BackendCapabilities/supportedQuantisations`` only when the packing
    /// `isQuantised`, so a dense bf16 or int8 tensor would otherwise pass the
    /// gate on its activation type alone and reach an `MPSMatrixDescriptor` that
    /// has no such `MPSDataType`. Declining is the honest answer: the dispatcher
    /// has backends that read those directly.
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
