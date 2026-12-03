/// Every method is nonisolated and synchronous; the dispatcher makes no promise about which thread calls it or that only one will — a backend needing serialization must own its own queue internally.
public protocol ComputeBackend: Sendable {
    var identifier: BackendIdentifier { get }

    var capabilities: BackendCapabilities { get }

    /// Has a default implementation most backends should use — overriding it claims to know something the roofline doesn't capture.
    func estimatedCost(of operation: OperationDescriptor) -> OperationCost?

    /// Without this hook, an accelerator backend's compile-on-first-use cost (orders of magnitude above steady state) lands inside the first token. Default: does nothing.
    func prewarm(_ operations: [OperationDescriptor]) async throws(EngineError)

    /// `output = input · weightsᵀ (+ bias)`, in the layout documented on `MatrixMultiplyRequest`.
    func matrixMultiply(
        _ request: MatrixMultiplyRequest, into output: inout MutableTensor
    ) throws(EngineError)

    func rmsNorm(
        _ request: NormalisationRequest, into output: inout MutableTensor
    ) throws(EngineError)

    func softmax(_ request: SoftmaxRequest, into output: inout MutableTensor) throws(EngineError)

    func rotaryEmbedding(
        _ request: RotaryRequest, into output: inout MutableTensor
    ) throws(EngineError)

    func activation(
        _ request: ActivationRequest, into output: inout MutableTensor
    ) throws(EngineError)

    func dequantise(
        _ view: TensorView, into output: inout MutableTensor
    ) throws(EngineError)
}

extension ComputeBackend {
    /// Priced at infinity (not refused) when capable but unmeasured — loses to any measured candidate, wins when it's the only option; this is what lets a new backend be used before it's benchmarked.
    public func estimatedCost(of operation: OperationDescriptor) -> OperationCost? {
        guard capabilities.supports(operation) else { return nil }
        let deviceAccelerated: Bool =
            if case .perDevice = capabilities.execution { true } else { false }
        guard let seconds = capabilities.performance.estimatedSeconds(for: operation) else {
            return OperationCost(
                backend: identifier, estimatedSeconds: .infinity, isMeasured: false,
                affinity: capabilities.affinity, isDeviceAccelerated: deviceAccelerated)
        }
        return OperationCost(
            backend: identifier, estimatedSeconds: seconds, isMeasured: true,
            affinity: capabilities.affinity, isDeviceAccelerated: deviceAccelerated)
    }

    public func prewarm(_ operations: [OperationDescriptor]) async throws(EngineError) {}
}

public struct OperationCost: Sendable, Equatable {
    public let backend: BackendIdentifier

    public let estimatedSeconds: Double

    public let isMeasured: Bool

    public let affinity: WorkloadAffinity

    public let isDeviceAccelerated: Bool

    public init(
        backend: BackendIdentifier, estimatedSeconds: Double, isMeasured: Bool,
        affinity: WorkloadAffinity, isDeviceAccelerated: Bool = false
    ) {
        self.backend = backend
        self.estimatedSeconds = estimatedSeconds
        self.isMeasured = isMeasured
        self.affinity = affinity
        self.isDeviceAccelerated = isDeviceAccelerated
    }
}

public protocol ProbeableBackend: Sendable {
    /// Known without an instance, so a calibration entry can be looked up before construction.
    static var backendIdentifier: BackendIdentifier { get }

    static func probe(calibration: CalibrationProfile) -> BackendAvailability
}

public enum BackendAvailability: Sendable {
    case available(any ComputeBackend)

    /// The reason should say what was checked — a sysctl name, a missing framework — not just "unavailable".
    case unavailable(reason: String)

    public var backend: (any ComputeBackend)? {
        if case .available(let backend) = self { backend } else { nil }
    }
}
