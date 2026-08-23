/// Chooses which backend runs each operation.
///
/// The dispatcher contains no knowledge of any particular backend and no
/// preference order. It asks every registered backend to price the operation
/// and takes the cheapest quote. Everything that looks like a policy decision —
/// prefill on the accelerator, decode on whatever has the bandwidth, small
/// operations on the CPU — is an *outcome* of the arithmetic in
/// ``PerformanceProfile/estimatedSeconds(for:)`` meeting the measured numbers,
/// not a rule written here.
///
/// This is what makes the design survive the next machine. An M4 has no AMX and
/// an SME backend instead; a Mac Studio has a GPU whose bandwidth is five times
/// this one's, which moves the decode answer. Neither requires an edit to this
/// file — only a different registry and a different calibration.
public struct BackendDispatcher: Sendable {
    /// Every backend available on this machine.
    public let backends: [any ComputeBackend]

    /// Forced choices, for benchmarking and for working around a backend that
    /// is fast and wrong.
    ///
    /// An override that names a backend which cannot run the operation is
    /// ignored rather than fatal: the override is a preference, and a
    /// preference that would break the model is not honoured.
    public let overrides: [OperationKind: BackendIdentifier]

    public init(
        backends: [any ComputeBackend],
        overrides: [OperationKind: BackendIdentifier] = [:]
    ) {
        self.backends = backends
        self.overrides = overrides
    }

    /// Builds a dispatcher from availability probes, dropping the backends this
    /// machine does not have.
    ///
    /// - Returns: the dispatcher, and why each rejected candidate was rejected.
    ///   The reasons are returned rather than logged because "why is this slow"
    ///   is usually answered by "the backend you assumed was running isn't".
    public static func discovering(
        _ candidates: [any ProbeableBackend.Type],
        calibration: CalibrationProfile = .appleM1,
        overrides: [OperationKind: BackendIdentifier] = [:]
    ) -> (dispatcher: BackendDispatcher, rejected: [BackendIdentifier: String]) {
        var available: [any ComputeBackend] = []
        var rejected: [BackendIdentifier: String] = [:]
        for candidate in candidates {
            switch candidate.probe(calibration: calibration) {
            case .available(let backend): available.append(backend)
            case .unavailable(let reason): rejected[candidate.backendIdentifier] = reason
            }
        }
        return (BackendDispatcher(backends: available, overrides: overrides), rejected)
    }

    /// Every quote for `operation`, cheapest first.
    ///
    /// Exposed because the ranking is the explanation. When a token rate is
    /// disappointing, the first question is what the dispatcher believed, and
    /// this answers it without a profiler.
    public func quotes(for operation: OperationDescriptor) -> [OperationCost] {
        backends.compactMap { $0.estimatedCost(of: operation) }.sorted { lhs, rhs in
            if lhs.estimatedSeconds != rhs.estimatedSeconds {
                return lhs.estimatedSeconds < rhs.estimatedSeconds
            }
            // Equal predictions: prefer the backend built for this regime. A
            // decode-shaped operation is bandwidth-bound at an arithmetic
            // intensity near 0.5, so a backend that says it is bandwidth-
            // favourable is the better guess when the numbers cannot separate
            // them.
            let preferred: WorkloadAffinity =
                operation.isDecodeShaped ? .bandwidthBound : .computeBound
            let lhsMatches = lhs.affinity == preferred
            let rhsMatches = rhs.affinity == preferred
            if lhsMatches != rhsMatches { return lhsMatches }
            // Measured beats guessed at equal cost.
            if lhs.isMeasured != rhs.isMeasured { return lhs.isMeasured }
            // Last resort: stable, so a dispatch decision is reproducible.
            return lhs.backend.rawValue < rhs.backend.rawValue
        }
    }

    /// The backend that should run `operation`.
    ///
    /// - Throws: ``EngineError/noBackendAvailable(operation:)`` when nothing
    ///   registered can run it. The description carries the shape and the
    ///   packing, which is almost always enough to see why.
    public func backend(
        for operation: OperationDescriptor
    ) throws(EngineError) -> any ComputeBackend {
        if let forced = overrides[operation.kind],
            let backend = backends.first(where: {
                $0.identifier == forced && $0.capabilities.supports(operation)
            })
        {
            return backend
        }
        guard let best = quotes(for: operation).first,
            let backend = backends.first(where: { $0.identifier == best.backend })
        else {
            throw EngineError.noBackendAvailable(operation: operation.description)
        }
        return backend
    }

    /// How a graph will be executed: which regions were compiled, and which
    /// nodes fall back to the per-operation path.
    public struct GraphPlan: Sendable {
        /// Regions handed to a compiling backend, in graph order.
        public let regions: [(backend: BackendIdentifier, nodes: Range<Int>)]

        /// Nodes no compiling backend would take.
        public let fallbackNodes: [Int]

        /// Dispatches per execution: one per compiled region plus one per
        /// fallback node.
        ///
        /// The number that decides whether compiling helped. With a dispatch
        /// floor of 89-116 µs, a 32-layer model driven one operation at a time
        /// spends 3.7 ms per token on floor alone and cannot exceed about 270
        /// tokens per second; the same model as one region spends 0.115 ms.
        public var dispatchCount: Int { regions.count + fallbackNodes.count }
    }

    /// Partitions a graph into the largest regions the compiling backends will
    /// take, leaving the rest to the per-operation path.
    ///
    /// Greedy from the front, largest run first. Not optimal — a smarter
    /// partition could sometimes trade a short region for a longer one later —
    /// and deliberately so: the gain from any partition is dominated by the
    /// first one that eliminates per-layer dispatch, and a search here would be
    /// a compiler this package has no business being.
    ///
    /// - Complexity: O(*nodes* · *backends*).
    public func plan(_ graph: ComputeGraph) -> GraphPlan {
        let compilers = backends.compactMap { $0 as? any GraphBackend }
        var regions: [(backend: BackendIdentifier, nodes: Range<Int>)] = []
        var fallback: [Int] = []
        var index = 0
        while index < graph.nodes.count {
            var best: (backend: BackendIdentifier, nodes: Range<Int>)?
            for compiler in compilers {
                let region = compiler.longestRegion(in: graph, from: index)
                if region.count > (best?.nodes.count ?? 0) {
                    best = (compiler.identifier, region)
                }
            }
            // A single-node region is not worth a compile: it pays the same
            // dispatch floor as the per-operation path and adds a compile.
            if let best, best.nodes.count > 1 {
                regions.append(best)
                index = best.nodes.upperBound
            } else {
                fallback.append(index)
                index += 1
            }
        }
        return GraphPlan(regions: regions, fallbackNodes: fallback)
    }

    /// Warms every backend for the operations a run is about to perform.
    ///
    /// Called once before generation. Runs the probes concurrently because an
    /// ANE model compile and a Metal pipeline build have nothing to do with
    /// each other and both are slow.
    public func prewarm(_ operations: [OperationDescriptor]) async throws(EngineError) {
        // Grouped per backend so each is told only about the shapes it will
        // actually be given, which is what an MPSGraph or Core ML backend needs
        // in order to compile the right executables and no others.
        var assignments: [BackendIdentifier: [OperationDescriptor]] = [:]
        for operation in operations {
            guard let backend = try? backend(for: operation) else { continue }
            assignments[backend.identifier, default: []].append(operation)
        }
        for backend in backends {
            guard let operations = assignments[backend.identifier] else { continue }
            try await backend.prewarm(operations)
        }
    }
}
