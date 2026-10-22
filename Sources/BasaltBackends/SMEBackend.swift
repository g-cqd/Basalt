public import BasaltCore

/// SME stub, unimplemented: a real port needs streaming mode (`smstart`/`smstop`) around each kernel, a runtime-read vector length via `rdsvl` (512 bits on M4, 128-2048 architecturally — never a fixed tile size), and the ZA accumulator tile via `fmopa`/`bfmopa` outer-product instructions.
/// The enable bit is per-thread and `await` moves threads, so a real kernel needs a dedicated pinned `Thread` per cluster and must never run inside a Swift `async` function — the next matrix instruction on a resumed thread would take SIGILL.
public struct SMEBackend: ComputeBackend, ProbeableBackend {
    public static let backendIdentifier: BackendIdentifier = "cpu.sme"

    public var identifier: BackendIdentifier { Self.backendIdentifier }
    public let capabilities: BackendCapabilities

    private init(capabilities: BackendCapabilities) {
        self.capabilities = capabilities
    }

    /// Checks the sysctl **value**, not just key presence: both keys exist and read 0 on this M1, so a presence-only check — or `__arm_has_sme()` — would report SME present and then SIGILL on the first instruction.
    public static let baseFeatureName = "FEAT_SME"
    public static let extendedFeatureName = "FEAT_SME2"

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
            // Per-cluster, not per-core: SME's ZA state is architecturally per-core but the underlying block is shared on Apple parts.
            execution: .perCluster(clusterCount: 1, unitsPerCluster: 1),
            preferredThreadCount: 1,
            affinity: .computeBound,
            performance: calibration[backendIdentifier]
                ?? .unmeasured(provenance: "no SME sweep on file for this machine"))
        return .available(SMEBackend(capabilities: capabilities))
    }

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
