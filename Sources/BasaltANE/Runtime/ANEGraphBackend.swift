import BasaltCore

import class Foundation.Thread

/// The accelerator, reached through a hand-built compiled region with its
/// weights resident as constants.
///
/// **Why this backend exists.** Measured on this machine against a
/// double-precision reference, in fp16:
///
/// | path | GFLOP/s | GFLOP/J |
/// |---|---|---|
/// | this backend | 9534 | ~1003 |
/// | the general graph API, same silicon | 5115 | ~327 |
/// | the GPU, forced GPU-only | 2287 | ~215 |
/// | the matrix coprocessor, fp32-accumulate | 1163 | ~200 |
///
/// The 1.9x over the general graph API is **residency**: weights compiled into
/// the region rather than streamed as inputs. Nothing else about the two paths
/// differs.
///
/// **Why it only participates at the region level.** The dispatch floor is
/// 89–116 µs and does not depend on shape — 0.099 ms at C=32 and 0.156 ms at
/// C=512. Driving this unit one operation at a time would cap a 32-layer model
/// near 270 tokens per second whatever the arithmetic rate. So
/// ``BackendCapabilities/supportedKinds`` is empty and
/// ``BackendCapabilities/participation`` names only
/// ``ParticipationLevels/compiledSubgraph``: the dispatcher will hand it whole
/// regions and will never route a single primitive here.
public struct ANEGraphBackend: GraphBackend, ProbeableBackend {
    public static let backendIdentifier: BackendIdentifier = ANEGraphBackendIdentifier

    public var identifier: BackendIdentifier { Self.backendIdentifier }
    public let capabilities: BackendCapabilities

    public var supportedOperations: Set<GraphOperation> {
        ANEGraphConstraints.supportedOperations
    }

    /// The largest weight blob this backend will compile into one region.
    ///
    /// 512 MiB, chosen with margin from a measured cliff. Chained 1x1
    /// convolutions over `[1, 1024, 1, 64]` compile, load and evaluate at 352
    /// projections and 704 MiB of resident constants; at 384 and 768 MiB the
    /// compiler's helper process dies with "Couldn't communicate with a helper
    /// application" and takes the compile with it.
    ///
    /// **This is now the only thing that limits fusion.** It used to be rotary
    /// embedding, which had no lowering and split every block of every model
    /// that uses one; it lowers to a grouped convolution, and 80 whole
    /// transformer blocks — 1440 nodes at 480 MiB — compile as one procedure.
    /// A 32-layer model 512 wide is 192 MiB and fits entire.
    public let maximumCompiledConstantBytes = 512 << 20

    private init(capabilities: BackendCapabilities) {
        self.capabilities = capabilities
    }

    /// Asks the machine whether the framework, the classes and the device are
    /// all present.
    ///
    /// Returns ``BackendAvailability/unavailable(reason:)`` naming which of the
    /// three is missing, so this package builds, tests and runs on hardware
    /// that cannot do any of this.
    public static func probe(calibration: CalibrationProfile) -> BackendAvailability {
        guard case .available = ANERuntime.availability else {
            let reason = ANERuntime.availability.reason ?? "unavailable"
            return .unavailable(reason: "\(reason); compiled regions are not usable here")
        }
        var performance =
            calibration[backendIdentifier]
            ?? .unmeasured(provenance: "no compiled-region sweep on file for this machine")
        // The constraints this backend encodes are what one compiler accepted on
        // one OS build. Running anyway is right — a compile failure is early and
        // legible — but the provenance says so, because a performance number
        // copied past the thing it describes is how a dispatcher ends up
        // choosing on fiction.
        if let warning = ANERuntime.buildWarning {
            performance.provenance += "; \(warning)"
        }
        return .available(
            ANEGraphBackend(
                capabilities: BackendCapabilities(
                    // Empty: this unit is not worth driving one primitive at a
                    // time, and saying so here is what stops the dispatcher
                    // trying.
                    supportedKinds: [],
                    supportedActivationTypes: [ANEGraphConstraints.boundaryDataType, .float32],
                    supportedQuantisations: [.none(.float16), .none(.float32)],
                    maxWorkingSetBytes: 512 << 20,
                    maxAllocationBytes: 512 << 20,
                    execution: .perDevice,
                    preferredThreadCount: 1,
                    affinity: .computeBound,
                    performance: performance,
                    participation: [.compiledSubgraph])))
    }

    /// Lowers a region, compiles it, and loads it with its weights resident.
    ///
    /// The lowering is pure and runs here; the compile is a blocking call into
    /// a system daemon that takes hundreds of milliseconds, so it runs on a
    /// dedicated thread rather than on the cooperative pool. Occupying a pool
    /// thread for that long starves every other task in the process, and a
    /// model load compiles one region per block.
    ///
    /// - Throws: ``EngineError/unsupportedOperation(backend:operation:)`` for a
    ///   region this hardware will not take, which the planner reads as a
    ///   request to split.
    /// - Complexity: hundreds of milliseconds. Called at load, never in a token.
    public func compile(_ graph: ComputeGraph) async throws(EngineError) -> any CompiledGraph {
        let program = try MILLowering.lower(graph)
        guard program.constantByteCount <= maximumCompiledConstantBytes else {
            throw refusal(
                "region \(graph.name) compiles in \(program.constantByteCount) bytes of "
                    + "constants, over the \(maximumCompiledConstantBytes) this backend accepts")
        }
        let coveredNodes = 0..<graph.nodes.count
        let overhead = ANEGraphConstraints.dispatchOverheadSeconds
        let outcome: Result<ANECompiledGraph, EngineError> = await withCheckedContinuation {
            continuation in
            let thread = Thread {
                do throws(EngineError) {
                    continuation.resume(
                        returning: .success(
                            try ANECompiledGraph(
                                program: program, backend: Self.backendIdentifier,
                                coveredNodes: coveredNodes, dispatchOverheadSeconds: overhead)))
                } catch {
                    continuation.resume(returning: .failure(error))
                }
            }
            thread.name = "basalt.ane.compile"
            thread.qualityOfService = .userInitiated
            thread.start()
        }
        return try outcome.get()
    }

    // MARK: - Per-operation primitives
    //
    // Every one throws, and `supportedKinds` is empty so the dispatcher never
    // calls them. That is the honest shape of this unit rather than an
    // omission: a single primitive here pays the same 89 µs floor as a whole
    // fused block, so routing one operation to it is strictly worse than
    // routing it to the CPU. The conformance exists because ``GraphBackend``
    // refines ``ComputeBackend``.

    private func regionOnly(_ what: String) -> EngineError {
        .unsupportedOperation(
            backend: Self.backendIdentifier.rawValue,
            operation: "\(what): this backend runs compiled regions only, because one primitive "
                + "costs the same \(ANEGraphConstraints.dispatchOverheadSeconds) s dispatch as a "
                + "whole block")
    }

    public func matrixMultiply(
        _ request: MatrixMultiplyRequest, into output: inout MutableTensor
    ) throws(EngineError) { throw regionOnly(request.descriptor.description) }

    public func rmsNorm(
        _ request: NormalisationRequest, into output: inout MutableTensor
    ) throws(EngineError) { throw regionOnly(request.descriptor.description) }

    public func softmax(
        _ request: SoftmaxRequest, into output: inout MutableTensor
    ) throws(EngineError) { throw regionOnly(request.descriptor.description) }

    public func rotaryEmbedding(
        _ request: RotaryRequest, into output: inout MutableTensor
    ) throws(EngineError) { throw regionOnly(request.descriptor.description) }

    public func activation(
        _ request: ActivationRequest, into output: inout MutableTensor
    ) throws(EngineError) { throw regionOnly(request.descriptor.description) }

    public func dequantise(
        _ view: TensorView, into output: inout MutableTensor
    ) throws(EngineError) { throw regionOnly("dequantise \(view.quantisation)") }
}
