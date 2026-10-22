public import BasaltCore
import Metal
import MetalPerformanceShaders

/// `transposeRight` means the weight layout this engine stores — `n` rows of `k` — is consumed directly by a BLAS-shaped kernel with nothing moved in memory.
/// fp16 operands with an fp32 result accumulate in fp32 (summing 4095 ones returns exactly `4095.0`, which fp16 can't represent) — the fast precision costs nothing at the output.
/// `Sendable` over ``MPSContext``: every buffer but the cached weight wraps is created and released inside one synchronous call, and `preferredThreadCount` is 1 because the device has one queue.
public struct MPSMatrixBackend: ComputeBackend, ProbeableBackend {
    /// Matches the calibration entry already on file for this API.
    public static let backendIdentifier: BackendIdentifier = "gpu.mps"

    public var identifier: BackendIdentifier { Self.backendIdentifier }
    public let capabilities: BackendCapabilities

    let context: MPSContext

    static let denseSchemes: Set<QuantisationScheme> = [.none(.float16), .none(.float32)]

    init(context: MPSContext, calibration: CalibrationProfile) {
        self.context = context
        capabilities = BackendCapabilities(
            supportedKinds: [.gemm, .gemv],
            supportedActivationTypes: [.float16, .float32],
            supportedQuantisations: Self.denseSchemes,
            // Read from the device, not assumed — the two really do differ (13.00 GiB resident vs. 8.888 GiB in one allocation on the machine this was written for).
            maxWorkingSetBytes: context.workingSetBytes,
            maxAllocationBytes: context.allocationBytes,
            execution: .perDevice,
            preferredThreadCount: 1,
            // Compute-bound, unlike ``BasaltMetal``: this backend carries a GEMM and nothing decode-shaped a quantised kernel would win.
            affinity: .computeBound,
            performance: calibration[Self.backendIdentifier]
                ?? .unmeasured(
                    provenance: "no MPS sweep taken through this backend; a controlled "
                        + "head-to-head on an idle machine is still to be run"))
    }

    /// Never traps; MPS ships with every macOS that has Metal, and the kernel object's nullable initialiser is handled in ``MPSMatrixBackend/matrixMultiply(_:into:)``.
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

    /// `supports(_:)` only consults `supportedQuantisations` when the packing `isQuantised`, so a dense bf16/int8 tensor would otherwise pass on activation type alone and reach an `MPSMatrixDescriptor` with no such `MPSDataType` — declined here instead.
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
