/// Names a backend for logging, calibration lookup, and dispatch overrides.
///
/// A plain string rather than an enum, because the whole point of the plugin
/// protocol is that the core does not enumerate its backends. An `SMEBackend`
/// added later must not require a case here.
public struct BackendIdentifier: Sendable, Hashable, Codable, RawRepresentable,
    ExpressibleByStringLiteral, CustomStringConvertible
{
    public let rawValue: String
    public init(rawValue: String) { self.rawValue = rawValue }
    public init(stringLiteral value: String) { self.rawValue = value }
    public var description: String { rawValue }
}

/// How a backend's parallelism scales, which decides how many threads it is
/// given.
///
/// The distinction is not cosmetic. The matrix coprocessor on this machine is
/// *per-cluster*, not per-core: aggregate throughput measured 1.2x at two
/// threads and then **collapsed to 0.42x at eight**, because eight cores
/// contend for one block and thrash it. A model that only knew "8 cores" would
/// run that backend two and a half times slower than a single thread.
public enum ExecutionDomain: Sendable, Hashable, Codable {
    /// One independent unit per core; throughput scales with thread count.
    case perCore(coreCount: Int)

    /// One shared unit per CPU cluster. `unitsPerCluster` is almost always 1;
    /// it exists so a future part with two blocks per cluster is expressible.
    case perCluster(clusterCount: Int, unitsPerCluster: Int)

    /// A single device with its own queue — GPU, ANE. Thread count on the host
    /// is irrelevant; what matters is submission cost.
    case perDevice

    /// The largest number of host threads that can profitably drive this
    /// backend at once.
    public var maximumUsefulConcurrency: Int {
        switch self {
        case .perCore(let coreCount): coreCount
        case .perCluster(let clusterCount, let unitsPerCluster): clusterCount * unitsPerCluster
        case .perDevice: 1
        }
    }
}

/// Which regime a backend is built for, used only to break ties between
/// backends the cost model prices equally.
///
/// The real decision is made by the roofline in ``PerformanceProfile``; this is
/// documentation the dispatcher can read.
public enum WorkloadAffinity: String, Sendable, Hashable, Codable {
    /// Wins when there is arithmetic to hide the memory behind — prefill.
    case computeBound
    /// Wins when the operation is a stream of weights — decode.
    case bandwidthBound
    /// No strong preference; a reference implementation, typically.
    case balanced
}

/// What a backend declares about itself, so the dispatcher never has to guess.
///
/// Every field exists because something would otherwise be assumed wrongly:
/// which precisions are real, which quantisations can be consumed without a
/// separate unpack pass, how much memory can be asked for in one go (the Metal
/// single-allocation ceiling here is 8.888 GiB against a 13.00 GiB working set,
/// so the two limits genuinely differ), how many threads to use, and how fast
/// it actually measured.
public struct BackendCapabilities: Sendable, Equatable {
    /// Operations this backend implements at all.
    public var supportedKinds: Set<OperationKind>

    /// Activation element types it can read and write.
    public var supportedActivationTypes: Set<TensorDataType>

    /// Weight packings it can consume. A scheme absent here does not mean the
    /// model cannot run — the dispatcher can route a ``OperationKind/dequantise``
    /// to another backend first — only that this one cannot read it directly.
    public var supportedQuantisations: Set<QuantisationScheme>

    /// Total bytes that may be resident for this backend at once.
    public var maxWorkingSetBytes: Int

    /// Largest single allocation. Distinct from the working set: on this
    /// machine's GPU it is 8.888 GiB against 13.00 GiB resident, so a weight
    /// matrix above the smaller number must be split even though it fits.
    public var maxAllocationBytes: Int

    /// How this backend's parallelism scales.
    public var execution: ExecutionDomain

    /// Threads the dispatcher should drive it with.
    ///
    /// Not derived from ``execution`` because the right answer is measured, not
    /// counted: the matrix coprocessor is one per cluster and collapses to
    /// 0.42x at eight threads, so its backend reports 1 even though the cluster
    /// has four cores.
    public var preferredThreadCount: Int

    /// Which regime this backend was built for.
    public var affinity: WorkloadAffinity

    /// Whether this backend offers only the individual primitives, or can also
    /// compile a region of the model and run it as one procedure.
    ///
    /// The distinction decides whether a unit is usable at all, not how fast it
    /// is. The accelerator here reaches 9534 GFLOP/s with weights compiled in
    /// as resident constants, but its dispatch floor is 89-116 µs *whatever the
    /// shape*, so driving it one operation at a time caps a 32-layer model near
    /// 270 tokens per second before any arithmetic happens. A backend that
    /// declares ``ParticipationLevels/compiledSubgraph`` is asking to be handed
    /// whole blocks; one that does not is asking not to be.
    public var participation: ParticipationLevels

    /// Measured throughput, used to price operations.
    public var performance: PerformanceProfile

    public init(
        supportedKinds: Set<OperationKind>,
        supportedActivationTypes: Set<TensorDataType>,
        supportedQuantisations: Set<QuantisationScheme>,
        maxWorkingSetBytes: Int,
        maxAllocationBytes: Int,
        execution: ExecutionDomain,
        preferredThreadCount: Int,
        affinity: WorkloadAffinity,
        performance: PerformanceProfile,
        participation: ParticipationLevels = .perOperation
    ) {
        self.supportedKinds = supportedKinds
        self.supportedActivationTypes = supportedActivationTypes
        self.supportedQuantisations = supportedQuantisations
        self.maxWorkingSetBytes = maxWorkingSetBytes
        self.maxAllocationBytes = maxAllocationBytes
        self.execution = execution
        self.preferredThreadCount = preferredThreadCount
        self.affinity = affinity
        self.performance = performance
        self.participation = participation
    }

    /// Whether this backend can execute `operation` at all.
    ///
    /// Three independent reasons to say no, checked separately so the caller
    /// can tell them apart: the kind is not implemented, a type or packing is
    /// not understood, or the working set does not fit.
    public func supports(_ operation: OperationDescriptor) -> Bool {
        guard supportedKinds.contains(operation.kind) else { return false }
        guard supportedActivationTypes.contains(operation.activationType) else { return false }
        if operation.weightQuantisation.isQuantised || operation.kind == .dequantise {
            guard supportedQuantisations.contains(operation.weightQuantisation) else {
                return false
            }
        }
        guard operation.trafficByteCount <= maxWorkingSetBytes else { return false }
        return true
    }
}
