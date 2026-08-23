import BasaltCore

/// The Scalable Matrix Extension backend — a stub that reports itself
/// unavailable on this machine, and the proof that a new accelerator can be
/// added without touching the core.
///
/// **Why this exists now, unimplemented.** M4 removed the AMX coprocessor and
/// added SME in its place, and the two are mutually exclusive on hardware: no
/// Apple part has both. An engine that plans to use the matrix unit therefore
/// needs *two* matrix backends, chosen at runtime, and the cost of discovering
/// that after the dispatcher is written is a rewrite of the dispatcher. Writing
/// the unavailable one first proves the seam holds: this file conforms to
/// ``ProbeableBackend`` and ``ComputeBackend``, is registered like any other
/// backend, and required no change to ``BackendDispatcher`` or to any existing
/// backend to add.
///
/// **What it would take to be real.** SME is public, documented, unprivileged
/// ARM architecture — unlike AMX, which is undocumented and reachable only
/// through reserved-encoding assembly — so a real implementation is ordinary
/// code rather than a reverse-engineering exercise:
///
/// 1. Enter streaming SVE mode (`smstart`) around each kernel and leave it
///    (`smstop`) before returning, because streaming mode changes the meaning
///    of the vector registers and no other code expects that.
/// 2. Read the streaming vector length at runtime with `rdsvl`; it is 512 bits
///    on the M4 but the architecture allows 128 to 2048, so nothing may be
///    written against a fixed tile size.
/// 3. Use the ZA accumulator tile with the outer-product instructions
///    (`fmopa` for fp32, `bfmopa`/`fmopa` widening for 16-bit inputs), which is
///    the same computational shape as AMX's `FMA32`/`FMA16` and so can reuse
///    the same blocking strategy.
/// 4. Keep it single-threaded per cluster and report
///    ``BackendCapabilities/preferredThreadCount`` accordingly. SME's ZA state
///    is per-core architecturally, but on Apple parts the underlying block is
///    shared, and the AMX measurement on this machine — aggregate throughput
///    rising to only 1.2x at two threads and **collapsing to 0.42x at eight** —
///    is the reason to measure before believing otherwise.
/// 5. Fill in a ``PerformanceProfile`` from a real sweep on real M4 hardware.
///    Until then the entry is absent and the backend competes as unmeasured.
///
/// Two constraints carry over from the coprocessor it replaces, both verified
/// rather than assumed:
///
/// - **The kernel cannot be written in Swift.** Swift exposes no SME, exactly
///   as it exposes no AMX, so the microkernel belongs in a C target built with
///   `-O2 -mcpu=...`. Only the capability declaration and the probe live here.
/// - **The enable bit is per-thread, and `await` moves threads.** The
///   coprocessor's `SET` must never be executed inside a Swift `async`
///   function: a continuation can resume on a different pool thread, and the
///   next matrix instruction on that thread takes SIGILL. A matrix backend
///   owns a dedicated pinned `Thread` per cluster which owns its own enable
///   bit. That is a correctness requirement, not a performance one, and it is
///   why ``ComputeBackend``'s primitives are synchronous and only
///   ``ComputeBackend/prewarm(_:)`` is `async`.
///
/// Nothing above touches private API, which is the other reason to prefer SME
/// where it exists.
public struct SMEBackend: ComputeBackend, ProbeableBackend {
    public static let backendIdentifier: BackendIdentifier = "cpu.sme"

    public var identifier: BackendIdentifier { Self.backendIdentifier }
    public let capabilities: BackendCapabilities

    private init(capabilities: BackendCapabilities) {
        self.capabilities = capabilities
    }

    /// The `sysctl` flags that decide whether this machine has SME.
    ///
    /// `FEAT_SME` is the base extension and `FEAT_SME2` adds the multi-vector
    /// forms a competitive GEMM wants. Both are checked so the capabilities can
    /// differ.
    ///
    /// **The value is what matters, not the key.** On this M1 both keys
    /// *exist* and read 0, so a probe that treated a successful `sysctlbyname`
    /// as evidence of support would report SME present on hardware that has
    /// none and then take SIGILL on the first instruction.
    ///
    /// Equally, do not reach for `__arm_has_sme()` from `<arm_sme.h>`: it
    /// SIGILLs on this machine rather than returning false.
    public static let baseFeatureName = "FEAT_SME"
    public static let extendedFeatureName = "FEAT_SME2"

    /// Asks the hardware, not the build settings.
    ///
    /// Returns ``BackendAvailability/unavailable(reason:)`` naming the sysctl
    /// that was checked, so a machine that *should* have SME and does not
    /// produces a diagnosable message rather than silence.
    public static func probe(calibration: CalibrationProfile) -> BackendAvailability {
        guard HardwareProbe.hasARMFeature(baseFeatureName) else {
            return .unavailable(
                reason: "hw.optional.arm.\(baseFeatureName) is not 1 on "
                    + "\(HardwareProbe.machineModel) (\(HardwareProbe.cpuBrand)); "
                    + "this part uses the AMX coprocessor instead, or has no matrix unit")
        }
        let hasSME2 = HardwareProbe.hasARMFeature(extendedFeatureName)
        var precisions: Set<TensorDataType> = [.float32, .float16]
        if hasSME2 { precisions.insert(.bfloat16) }
        let capabilities = BackendCapabilities(
            supportedKinds: [.gemm, .gemv],
            supportedActivationTypes: precisions,
            supportedQuantisations: [.none(.float32), .none(.float16)],
            maxWorkingSetBytes: HardwareProbe.physicalMemoryBytes,
            maxAllocationBytes: HardwareProbe.physicalMemoryBytes,
            // Per-cluster, not per-core: see the doc comment's point 4.
            execution: .perCluster(clusterCount: 1, unitsPerCluster: 1),
            preferredThreadCount: 1,
            affinity: .computeBound,
            performance: calibration[backendIdentifier]
                ?? .unmeasured(provenance: "no SME sweep on file for this machine"))
        return .available(SMEBackend(capabilities: capabilities))
    }

    // MARK: - Primitives
    //
    // Every one throws. That is correct rather than lazy: `probe` cannot return
    // an instance on hardware without SME, so on this machine none of these is
    // reachable, and on hardware with SME an unimplemented kernel must fail
    // loudly rather than fall back and quietly cost 20x. The dispatcher never
    // routes here anyway — an unavailable backend is not in the registry.

    private func unimplemented(_ what: String) -> EngineError {
        .unsupportedOperation(backend: Self.backendIdentifier.rawValue, operation: what)
    }

    public func matrixMultiply(
        _ request: MatrixMultiplyRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        throw unimplemented(request.descriptor.description)
    }

    public func rmsNorm(
        _ request: NormalisationRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        throw unimplemented(request.descriptor.description)
    }

    public func softmax(
        _ request: SoftmaxRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        throw unimplemented(request.descriptor.description)
    }

    public func rotaryEmbedding(
        _ request: RotaryRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        throw unimplemented(request.descriptor.description)
    }

    public func activation(
        _ request: ActivationRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        throw unimplemented(request.descriptor.description)
    }

    public func dequantise(
        _ view: TensorView, into output: inout MutableTensor
    ) throws(EngineError) {
        throw unimplemented("dequantise \(view.quantisation)")
    }
}
