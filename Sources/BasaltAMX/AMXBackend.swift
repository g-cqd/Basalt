import BasaltCore
import CBasaltAMX

/// The CPU matrix coprocessor: an fp16 GEMM that accumulates in fp32, driven
/// from one pinned thread per machine.
///
/// **What this backend is for.** Prefill. The array multiplies a 32x32 tile per
/// issue and this kernel accumulates it into the single fp32 tile that `matfp`
/// datatype mode 3 spreads across all 64 rows of Z, so the natural unit of work
/// is a 32-row block of output. It is the compute-bound half of the machine,
/// reachable without a GPU submission and without a driver.
///
/// **The precision correction, stated where it will be read.** The widely quoted
/// 3046 GFLOP/s AMX figure is the *fp16-accumulate* operation and is
/// numerically unusable — `2049 + 1.0` returns `2048.0`. The array issues 1024
/// multiply-accumulates per slot whatever the input precision, so fp32
/// accumulation costs exactly 2x and cannot be bought back. Everything here uses
/// the fp32-accumulate path, and that is the ceiling this backend competes at.
///
/// **What it does not do.** Normalisation, softmax, rotary embedding and
/// activation are absent from ``BackendCapabilities/supportedKinds`` for the same
/// reason they are absent from the GPU backend: they are cheap elementwise
/// passes with no matrix structure, and there is nothing a coprocessor that
/// multiplies 32x32 tiles can do for them. ``OperationKind/gemv`` is absent for a
/// sharper reason — see ``estimatedCost(of:)``.
///
/// ### Concurrency
/// `Sendable`, and every primitive is synchronous, which is not an accident of
/// the protocol: the enable bit is per thread and an `await` can resume on
/// another one, so the kernel must never be reachable across a suspension. It is
/// reachable only through ``AMXWorker``, whose ``AMXThreadToken`` cannot be
/// constructed anywhere else. Callers are serialised there, and
/// ``BackendCapabilities/preferredThreadCount`` reports 1 because aggregate
/// throughput measured 1.2x at two threads and **0.42x at eight**.
public struct AMXBackend: ComputeBackend, ProbeableBackend {
    /// Matches the calibration entry already on file for this kernel, so the
    /// measurements taken before the backend existed price it.
    public static let backendIdentifier: BackendIdentifier = "cpu.amx"

    public var identifier: BackendIdentifier { Self.backendIdentifier }
    public let capabilities: BackendCapabilities

    /// Weight matrices already in the coprocessor's panel layout.
    let packed: PackedWeightCache

    /// The precision the kernel multiplies in. Nothing else is accepted, and
    /// ``estimatedCost(of:)`` is what keeps the dispatcher from offering it.
    static let kernelType: TensorDataType = .float16

    init(calibration: CalibrationProfile) {
        let memory = HardwareProbe.physicalMemoryBytes
        packed = PackedWeightCache(budgetBytes: memory / 8)
        capabilities = BackendCapabilities(
            // GEMM only. See `estimatedCost(of:)`.
            supportedKinds: [.gemm],
            // fp16 in, fp16 out of the multiplier, fp32 out of the accumulator.
            // An fp32 activation is narrowed on the way in, which is sound for
            // the same reason the GPU's fp16 path narrows: the weights it meets
            // are fp16, so the product's precision was already bounded by them.
            supportedActivationTypes: [.float16, .float32],
            supportedQuantisations: [.none(.float16)],
            // The coprocessor reads ordinary memory; the machine is the limit.
            maxWorkingSetBytes: memory,
            maxAllocationBytes: memory,
            // A fact about the machine, reported honestly even though this
            // backend drives one cluster: see ``AMXWorker``.
            execution: .perCluster(
                clusterCount: HardwareProbe.performanceClusterCount, unitsPerCluster: 1),
            preferredThreadCount: 1,
            affinity: .computeBound,
            performance: calibration[Self.backendIdentifier]
                ?? .unmeasured(
                    provenance: "no AMX sweep taken through this backend; a controlled "
                        + "head-to-head on an idle machine is still to be run"))
    }

    /// Asks the silicon, by executing an AMX instruction and catching the trap.
    ///
    /// There is no `sysctl` for a coprocessor Apple does not document, so the
    /// probe is `set` followed by `clr` under a temporary `SIGILL` handler.
    /// Returns ``BackendAvailability/unavailable(reason:)`` naming the part, which
    /// is the diagnosable answer on an M4 and later: AMX was removed and replaced
    /// by SME, the two are mutually exclusive, and ``SMEBackend`` is the one that
    /// should report available there.
    ///
    /// - Complexity: O(1), and the trap is caught once per process and cached.
    public static func probe(calibration: CalibrationProfile) -> BackendAvailability {
        guard camx_available() else {
            return .unavailable(
                reason: "the AMX enable instruction took SIGILL on "
                    + "\(HardwareProbe.machineModel) (\(HardwareProbe.cpuBrand)); "
                    + "this part has no matrix coprocessor, or uses SME instead")
        }
        return .available(AMXBackend(calibration: calibration))
    }

    /// Declines every operation this kernel cannot multiply, including two the
    /// declared capabilities would otherwise wave through.
    ///
    /// Overriding the roofline default needs justifying, and there are two
    /// things here the capability model genuinely cannot express.
    ///
    /// **Dense weights are never checked against
    /// ``BackendCapabilities/supportedQuantisations``.**
    /// That set is consulted only when the packing `isQuantised`, so declaring
    /// `.none(.float16)` there does nothing for a dense fp32 weight matrix — it
    /// would pass the gate on the activation type alone and reach a kernel that
    /// only multiplies fp16. Narrowing the *weights* silently is not an option:
    /// unlike an activation, they are the operand that bounds the answer's
    /// precision, and rounding them would be a precision claim made behind the
    /// caller's back.
    ///
    /// **A one-row product costs a 32-row one.** The tile is 32x32 and the
    /// packer zero-pads to it, so a GEMV does 32 times the arithmetic it is
    /// priced for and the roofline would underestimate it by that factor.
    /// Declining is the honest answer rather than quoting a number that is
    /// wrong by 32x; the primitive still *computes* `m = 1` correctly, because a
    /// caller that reaches past the dispatcher deserves a right answer and not a
    /// refusal.
    ///
    /// - Complexity: O(1).
    public func estimatedCost(of operation: OperationDescriptor) -> OperationCost? {
        guard operation.weightQuantisation == .none(Self.kernelType) else { return nil }
        guard operation.rows > 1 else { return nil }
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
    // Absent from `supportedKinds`, so the dispatcher never routes them. They
    // throw rather than falling back to a scalar loop, because a silent CPU
    // fallback inside a coprocessor backend is invisible in a profile and costs
    // a factor of hundreds with nothing to point at.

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

    /// The coprocessor reads no packing. Unpacking belongs to a backend that
    /// has a decoder, and the dispatcher will route it to one.
    public func dequantise(
        _ view: TensorView, into output: inout MutableTensor
    ) throws(EngineError) {
        throw outOfScope("dequantise \(view.quantisation)")
    }
}
