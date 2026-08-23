/// A source of transformer primitives, plus an honest account of what it can do
/// and how fast it did it when measured.
///
/// This is the seam the whole engine is built around. The core never names a
/// backend, never branches on which one it has, and never assumes one is better
/// than another — it asks each what it supports, prices the operation against
/// each one's measured roofline, and dispatches. Adding a backend is adding a
/// conformance and putting it in the registry; nothing already written changes.
///
/// That constraint is not architectural taste. Two concrete futures depend on
/// it. The first is private API: raw AMX assembly reaches 3046 GFLOP/s against
/// 1283 for the best public fp16 path, and MPSGraph's default fp16 routing
/// reaches 5189 by silently using the ANE — both are backends that will slot in
/// behind this protocol without touching the dispatcher. The second is
/// hardware: M4 removed AMX and added SME, and the two are mutually exclusive,
/// so a machine either has an `AMXBackend` or an `SMEBackend` and the core must
/// not know which.
///
/// ### Concurrency
/// `Sendable`, and every method is nonisolated and synchronous. A backend that
/// needs a serial queue owns one internally — the dispatcher makes no promise
/// about which thread calls it, and makes no promise that only one will.
/// ``BackendCapabilities/preferredThreadCount`` is how a backend that must not
/// be called concurrently says so: the matrix coprocessor reports 1 because it
/// is shared per cluster and aggregate throughput *falls to 0.42x* at eight
/// threads.
public protocol ComputeBackend: Sendable {
    /// Names this backend for logging, calibration lookup, and overrides.
    var identifier: BackendIdentifier { get }

    /// What it supports and how fast it measured.
    var capabilities: BackendCapabilities { get }

    /// Predicted cost of `operation`, or `nil` if this backend cannot run it.
    ///
    /// Has a default implementation over ``BackendCapabilities``, which is what
    /// almost every backend should use: overriding it means claiming to know
    /// something the roofline does not capture, and that claim should be
    /// justified in the override's own doc comment.
    func estimatedCost(of operation: OperationDescriptor) -> OperationCost?

    /// Gives the backend a chance to compile, allocate, or warm caches for
    /// shapes it is about to see.
    ///
    /// The seam for the accelerator backends. An MPSGraph backend compiles one
    /// executable per shape; a Core ML / ANE backend must compile and load an
    /// `.mlmodelc` before its first inference, which is why its *first* call
    /// costs orders of magnitude more than its steady state. Without this hook
    /// that cost lands inside the first token the reader waits for.
    ///
    /// Default: does nothing, which is correct for every CPU backend.
    func prewarm(_ operations: [OperationDescriptor]) async throws(EngineError)

    /// `output = input · weightsᵀ (+ bias)`, in the layout documented on
    /// ``MatrixMultiplyRequest``.
    func matrixMultiply(
        _ request: MatrixMultiplyRequest, into output: inout MutableTensor
    ) throws(EngineError)

    /// Root-mean-square normalisation.
    func rmsNorm(
        _ request: NormalisationRequest, into output: inout MutableTensor
    ) throws(EngineError)

    /// Row-wise softmax.
    func softmax(_ request: SoftmaxRequest, into output: inout MutableTensor) throws(EngineError)

    /// Rotary position embedding.
    func rotaryEmbedding(
        _ request: RotaryRequest, into output: inout MutableTensor
    ) throws(EngineError)

    /// SiLU or GeLU, gated or not.
    func activation(
        _ request: ActivationRequest, into output: inout MutableTensor
    ) throws(EngineError)

    /// Unpacks quantised weights into `output`'s element type.
    ///
    /// A separate primitive rather than an implementation detail of
    /// ``matrixMultiply(_:into:)`` because a backend that cannot read a packing
    /// directly can still run the model: the dispatcher routes the unpack to a
    /// backend that can, then hands the result over. That is the mechanism by
    /// which a GPU kernel with no Q6_K reader still runs a Q6_K model.
    func dequantise(
        _ view: TensorView, into output: inout MutableTensor
    ) throws(EngineError)
}

extension ComputeBackend {
    /// Prices `operation` against this backend's declared capabilities and
    /// measured roofline.
    ///
    /// An operation the capabilities reject costs nothing to reject. An
    /// operation the capabilities accept but the calibration has never seen is
    /// still runnable, so it is priced at infinity rather than refused: it will
    /// lose to any measured candidate and win when it is the only one. That
    /// asymmetry is what lets a brand-new backend be added and used before
    /// anybody has benchmarked it.
    public func estimatedCost(of operation: OperationDescriptor) -> OperationCost? {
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

    public func prewarm(_ operations: [OperationDescriptor]) async throws(EngineError) {}
}

/// What one backend says an operation will cost it.
public struct OperationCost: Sendable, Equatable {
    /// Which backend this is a quote from.
    public let backend: BackendIdentifier

    /// Predicted wall time in seconds. `.infinity` means "I can run this but
    /// nobody has measured me".
    public let estimatedSeconds: Double

    /// Whether ``estimatedSeconds`` came from real numbers.
    public let isMeasured: Bool

    /// The quoting backend's declared regime, used only to break ties.
    public let affinity: WorkloadAffinity

    public init(
        backend: BackendIdentifier, estimatedSeconds: Double, isMeasured: Bool,
        affinity: WorkloadAffinity
    ) {
        self.backend = backend
        self.estimatedSeconds = estimatedSeconds
        self.isMeasured = isMeasured
        self.affinity = affinity
    }
}

/// A backend that can decide at runtime whether this machine has it.
///
/// Kept separate from ``ComputeBackend`` so that the availability probe is a
/// *type-level* question — "does this hardware exist" — answered before an
/// instance is built, and so that the answer can carry a reason. The SME
/// backend needs exactly this: on an M1 it must report unavailable with the
/// sysctl it checked, not throw from every call.
public protocol ProbeableBackend: Sendable {
    /// The identifier this type will report, known without an instance so a
    /// calibration entry can be looked up before construction.
    static var backendIdentifier: BackendIdentifier { get }

    /// Checks the hardware and builds an instance if it is there.
    ///
    /// - Parameter calibration: measurements for this machine. A backend takes
    ///   its own entry if there is one and reports itself unmeasured if not.
    static func probe(calibration: CalibrationProfile) -> BackendAvailability
}

/// The result of asking a backend whether this machine can run it.
public enum BackendAvailability: Sendable {
    case available(any ComputeBackend)

    /// Not present, with the reason stated in terms of what was checked — a
    /// sysctl name, a missing framework, a device query. "Unavailable" with no
    /// reason is a support burden.
    case unavailable(reason: String)

    /// The backend, if there is one.
    public var backend: (any ComputeBackend)? {
        if case .available(let backend) = self { backend } else { nil }
    }
}
