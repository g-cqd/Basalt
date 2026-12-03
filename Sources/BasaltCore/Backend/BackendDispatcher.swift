/// Contains no backend-specific policy: asks every registered backend to price the operation and takes the cheapest quote.
public struct BackendDispatcher: Sendable {
    public let backends: [any ComputeBackend]

    /// An override naming a backend that can't run the operation is ignored, not fatal — a preference must never break the model.
    public let overrides: [OperationKind: BackendIdentifier]

    public init(
        backends: [any ComputeBackend],
        overrides: [OperationKind: BackendIdentifier] = [:]
    ) {
        self.backends = backends
        self.overrides = overrides
    }

    public static func discovering(
        _ candidates: [any ProbeableBackend.Type],
        calibration: CalibrationProfile = .unmeasured,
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
    public func quotes(for operation: OperationDescriptor) -> [OperationCost] {
        backends.compactMap { $0.estimatedCost(of: operation) }
            .sorted { lhs, rhs in
                if lhs.estimatedSeconds != rhs.estimatedSeconds {
                    return lhs.estimatedSeconds < rhs.estimatedSeconds
                }
                // Equal predictions: prefer the backend built for this regime (decode is bandwidth-bound at arithmetic intensity ~0.5).
                let preferred: WorkloadAffinity =
                    operation.isDecodeShaped ? .bandwidthBound : .computeBound
                let lhsMatches = lhs.affinity == preferred
                let rhsMatches = rhs.affinity == preferred
                if lhsMatches != rhsMatches { return lhsMatches }
                if lhs.isMeasured != rhs.isMeasured { return lhs.isMeasured }
                // Equal unmeasured predictions with neither matching the preferred affinity: prefer a dedicated
                // device accelerator (GPU / ANE, `.perDevice`) over a general CPU fallback (`.perCore`) so an
                // uncalibrated Metal backend still runs the prefill LM head on GPU instead of scalar CPU!
                if lhs.isDeviceAccelerated != rhs.isDeviceAccelerated {
                    return lhs.isDeviceAccelerated
                }
                // Last resort: stable, so a dispatch decision is reproducible.
                return lhs.backend.rawValue < rhs.backend.rawValue
            }
    }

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

    /// How a graph will be executed: which regions were compiled, and which nodes fall back to the per-operation path.
    public struct GraphPlan: Sendable {
        public let regions: [(backend: BackendIdentifier, nodes: Range<Int>)]

        public let fallbackNodes: [Int]

        /// The number that decides whether compiling helped: at an 89-116 µs dispatch floor, one region beats one-node-at-a-time by roughly 32x on a 32-layer model.
        public var dispatchCount: Int { regions.count + fallbackNodes.count }
    }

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
            // A single-node region isn't worth compiling: same dispatch floor as per-operation, plus a compile.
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

    public func prewarm(_ operations: [OperationDescriptor]) async throws(EngineError) {
        // Grouped per backend so each backend only sees the shapes it'll actually run — required for MPSGraph/Core ML to compile the right executables.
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
