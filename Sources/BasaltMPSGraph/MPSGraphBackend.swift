public import BasaltCore
import BasaltMPS
import Metal
import MetalPerformanceShadersGraph

/// `Sendable` over `MPSContext` and a lock-guarded executable cache; `preferredThreadCount` is 1 — one device, one queue.
public struct MPSGraphBackend: ComputeBackend, ProbeableBackend {
    /// The *default*-placement (GPU-only) identifier; an instance's actual placement is reported by `identifier`, which can differ.
    public static let backendIdentifier: BackendIdentifier = "gpu.mpsgraph"

    public let identifier: BackendIdentifier
    public let capabilities: BackendCapabilities

    public let placement: MPSGraphPlacement

    let context: MPSContext
    let executables: MPSGraphExecutableCache

    static let denseSchemes: Set<QuantisationScheme> = [.none(.float16), .none(.float32)]

    init(context: MPSContext, placement: MPSGraphPlacement, calibration: CalibrationProfile) {
        self.context = context
        self.placement = placement
        self.executables = MPSGraphExecutableCache()
        let identifier = BackendIdentifier(rawValue: placement.calibrationIdentifier)
        self.identifier = identifier
        capabilities = BackendCapabilities(
            supportedKinds: [.gemm, .gemv],
            supportedActivationTypes: [.float16, .float32],
            supportedQuantisations: Self.denseSchemes,
            maxWorkingSetBytes: context.workingSetBytes,
            maxAllocationBytes: context.allocationBytes,
            execution: .perDevice,
            preferredThreadCount: 1,
            affinity: .computeBound,
            performance: calibration[identifier]
                ?? .unmeasured(
                    provenance: "no MPSGraph sweep taken through this backend at "
                        + "\(placement) placement; a controlled head-to-head on an idle "
                        + "machine is still to be run"))
    }

    public static func probe(calibration: CalibrationProfile) -> BackendAvailability {
        probe(placement: .gpu, calibration: calibration)
    }

    /// Returns `.unavailable` rather than trapping when this build's MPSGraph lacks the private placement key — checked via the Objective-C runtime before anything is written, since writing an unknown key through key-value coding raises an uncatchable exception.
    public static func probe(
        placement: MPSGraphPlacement, calibration: CalibrationProfile
    ) -> BackendAvailability {
        switch MPSContext.make() {
            case .failure(let reason):
                return .unavailable(reason: reason)
            case .success(let context):
                guard placement == .automatic || MPSGraphPlacement.isSupported else {
                    return .unavailable(
                        reason: "MPSGraphCompilationDescriptor on this build has no "
                            + "\(MPSGraphPlacement.key) property, so a graph cannot be pinned "
                            + "to \(placement); only .automatic placement is available, and it "
                            + "routes fp16 matrix multiplication to the neural engine")
                }
                return .available(
                    MPSGraphBackend(
                        context: context, placement: placement, calibration: calibration))
        }
    }

    /// Declines weights of an element type the graph has no `MPSDataType` for — `BackendCapabilities/supports(_:)` alone can't catch this, since it only consults `supportedQuantisations` for *packed* weights.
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
        .unsupportedOperation(backend: identifier.rawValue, operation: what)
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
