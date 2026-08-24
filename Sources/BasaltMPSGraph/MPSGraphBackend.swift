import BasaltCore
import BasaltMPS
import Metal
import MetalPerformanceShadersGraph

/// An `MPSGraph` GEMM, with the silicon it runs on made explicit.
///
/// **Why this is a separate backend from ``MPSMatrixBackend``.** They are not the
/// same kernel with a different front end. `MPSGraph` compiles an executable per
/// shape, and for fp16 it routes the multiply to the neural engine unless it is
/// told not to — which measured 5115 GFLOP/s against 2287 for the same graph
/// pinned to the GPU and 1918 for `MPSMatrixMultiplication`. Three different
/// pieces of silicon behind three APIs that look interchangeable.
///
/// **Why the default placement is GPU-only and not the fast one.** Because a
/// dispatcher chooses on measured numbers, and a backend whose hardware changes
/// underneath it has no stable numbers to offer. ``probe(calibration:)`` returns
/// a GPU-pinned backend filed under `gpu.mpsgraph`; a caller who wants the
/// accelerator asks for it by name with ``probe(placement:calibration:)`` and
/// gets a backend filed under `ane.mpsgraph`, whose entry describes the
/// accelerator. Nothing is hidden in either direction.
///
/// **What must never be measured here.** On an accelerator-placed graph,
/// `MTLCommandBuffer`'s `GPUStartTime` and `GPUEndTime` time an empty command
/// buffer and read about 74,000x too fast. Nothing in this target exposes a
/// GPU-timer duration; wall clock around verified output is the only honest
/// timing on these paths. See ``MPSGraphPlacement``.
///
/// ### Concurrency
/// `Sendable` over ``MPSContext`` and a lock-guarded executable cache.
/// ``BackendCapabilities/preferredThreadCount`` is 1: one device, one queue.
public struct MPSGraphBackend: ComputeBackend, ProbeableBackend {
    /// The identifier of the *default* placement, which is GPU-only.
    ///
    /// The type has two identities because it has two placements, and
    /// ``ProbeableBackend`` has one static. This is the one ``probe(calibration:)``
    /// produces; ``identifier`` is what an instance actually reports.
    public static let backendIdentifier: BackendIdentifier = "gpu.mpsgraph"

    public let identifier: BackendIdentifier
    public let capabilities: BackendCapabilities

    /// Where this instance's graphs are allowed to run.
    public let placement: MPSGraphPlacement

    let context: MPSContext
    let executables: MPSGraphExecutableCache

    /// Weight packings this backend multiplies directly.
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

    /// Builds a GPU-pinned backend, or reports why this machine has none.
    ///
    /// - Complexity: O(1); no graph is compiled here.
    public static func probe(calibration: CalibrationProfile) -> BackendAvailability {
        probe(placement: .gpu, calibration: calibration)
    }

    /// Builds a backend whose graphs run where `placement` says.
    ///
    /// Returns ``BackendAvailability/unavailable(reason:)`` naming what was
    /// checked — an absent Metal device, or a build of MPSGraph that no longer
    /// carries the private placement key — and never traps. The second case
    /// matters: writing an unknown key through key-value coding raises an
    /// Objective-C exception that Swift cannot catch, so the property is checked
    /// with the runtime *before* anything is written to it.
    ///
    /// - Complexity: O(1).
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

    /// Declines dense weights of an element type the graph has no `MPSDataType`
    /// for, which ``BackendCapabilities/supports(_:)`` cannot: it consults
    /// ``BackendCapabilities/supportedQuantisations`` only for *packed* weights.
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
    //
    // MPSGraph has nodes for every one of these, and a *fused region* backend
    // built on it would be a real thing to have — that is what
    // ``ParticipationLevels/compiledSubgraph`` describes. Offering them one at a
    // time is the shape that does not pay: each would compile its own executable
    // and pay its own submission, which is the cost this API's per-shape compile
    // already makes the largest term at decode.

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
