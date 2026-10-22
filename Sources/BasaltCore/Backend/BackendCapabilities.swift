/// A plain string, not an enum: the core must not enumerate backends, so a new one never needs a case added here.
public struct BackendIdentifier: Sendable, Hashable, Codable, RawRepresentable,
    ExpressibleByStringLiteral, CustomStringConvertible
{
    public let rawValue: String
    public init(rawValue: String) { self.rawValue = rawValue }
    public init(stringLiteral value: String) { self.rawValue = value }
    public var description: String { rawValue }
}

/// Not cosmetic: the matrix coprocessor is per-cluster, not per-core — aggregate throughput collapses to 0.42x at eight threads if driven as 8 independent cores.
public enum ExecutionDomain: Sendable, Hashable, Codable {
    case perCore(coreCount: Int)

    case perCluster(clusterCount: Int, unitsPerCluster: Int)

    case perDevice

    public var maximumUsefulConcurrency: Int {
        switch self {
            case .perCore(let coreCount): coreCount
            case .perCluster(let clusterCount, let unitsPerCluster): clusterCount * unitsPerCluster
            case .perDevice: 1
        }
    }
}

/// Used only to break ties between backends the cost model prices equally — the roofline in `PerformanceProfile` makes the real decision.
public enum WorkloadAffinity: String, Sendable, Hashable, Codable {
    case computeBound
    case bandwidthBound
    case balanced
}

/// What a backend declares about itself, so the dispatcher never has to guess.
public struct BackendCapabilities: Sendable, Equatable {
    public var supportedKinds: Set<OperationKind>

    public var supportedActivationTypes: Set<TensorDataType>

    /// A scheme absent here doesn't mean the model can't run — the dispatcher can route a `dequantise` through another backend first.
    public var supportedQuantisations: Set<QuantisationScheme>

    public var maxWorkingSetBytes: Int

    /// Distinct from the working set: on this machine's GPU it's 8.888 GiB vs 13.00 GiB resident, so a matrix above this must be split even though it fits in the working set.
    public var maxAllocationBytes: Int

    public var execution: ExecutionDomain

    public var preferredThreadCount: Int

    public var affinity: WorkloadAffinity

    /// Decides whether a unit is usable at all: the accelerator's 89-116 µs per-dispatch floor caps per-operation use near 270 tokens/sec regardless of arithmetic speed, so a backend declaring `compiledSubgraph` is asking to be handed whole blocks.
    public var participation: ParticipationLevels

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
