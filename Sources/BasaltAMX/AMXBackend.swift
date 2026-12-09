public import BasaltCore
import CBasaltAMX

// fp32-accumulate is the only usable path: the coprocessor's fp16-accumulate mode is not a real accumulator (`2049 + 1.0` returns `2048.0`), and the array issues 1024 MACs/slot regardless of input precision, so fp32 accumulation costs exactly 2x with no way to buy it back.
//
// Sendable; every primitive is synchronous because the AMX enable bit is per thread and reachable only through `AMXWorker`, whose `AMXThreadToken` cannot cross a suspension point.
public struct AMXBackend: ComputeBackend, ProbeableBackend {
    public static let backendIdentifier: BackendIdentifier = "cpu.amx"

    public var identifier: BackendIdentifier { Self.backendIdentifier }
    public let capabilities: BackendCapabilities

    let packed: PackedWeightCache

    let supportsBFloat16: Bool

    init(calibration: CalibrationProfile) {
        let memory = HardwareProbe.physicalMemoryBytes
        let hasBF16 = camx_has_bf16()
        self.supportsBFloat16 = hasBF16
        packed = PackedWeightCache(budgetBytes: memory / 8)
        let activationTypes: Set<TensorDataType> = hasBF16 ? [.float16, .bfloat16, .int8] : [.float16, .int8]
        let quantisations: Set<QuantisationScheme> =
            hasBF16 ? [.none(.float16), .none(.bfloat16), .none(.int8)] : [.none(.float16), .none(.int8)]
        capabilities = BackendCapabilities(
            supportedKinds: [.gemm],
            // The kernel consumes fp16, bf16 (M2/M3+) or int8 operands directly; fp32 storage is not permission to narrow.
            supportedActivationTypes: activationTypes,
            supportedQuantisations: quantisations,
            // Coprocessor reads ordinary memory, so the machine's memory is the limit.
            maxWorkingSetBytes: memory,
            maxAllocationBytes: memory,
            execution: .perCluster(
                clusterCount: HardwareProbe.performanceClusterCount, unitsPerCluster: 1),
            preferredThreadCount: 1,
            affinity: .computeBound,
            performance: calibration[Self.backendIdentifier]
                ?? .unmeasured(
                    provenance: "no AMX sweep taken through this backend; a controlled "
                        + "head-to-head on an idle machine is still to be run"))
    }

    // No documented availability API: the guarded enable-instruction probe, not a chip-generation label, decides support.
    public static func probe(calibration: CalibrationProfile) -> BackendAvailability {
        guard camx_available() else {
            return .unavailable(
                reason: "the AMX enable instruction took SIGILL on "
                    + "\(HardwareProbe.machineModel) (\(HardwareProbe.cpuBrand)); "
                    + "this part has no matrix coprocessor, or uses SME instead")
        }
        return .available(AMXBackend(calibration: calibration))
    }

    // Dense (non-quantised) weights skip the `supportedQuantisations` gate entirely, so the first guard below is the only thing stopping an fp32 weight matrix from reaching an fp16-only kernel.
    // GEMV is declined, not mispriced: the 32x32 tile is zero-padded for m=1, so a one-row product costs the full 32-row tile and the roofline would underprice it by 32x.
    public func estimatedCost(of operation: OperationDescriptor) -> OperationCost? {
        let validPair =
            (operation.weightQuantisation == .none(.float16) && operation.activationType == .float16)
            || (supportsBFloat16 && operation.weightQuantisation == .none(.bfloat16)
                && operation.activationType == .bfloat16)
            || (operation.weightQuantisation == .none(.int8) && operation.activationType == .int8)
        guard validPair else { return nil }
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

    // These throw rather than falling back to a scalar loop: a silent CPU fallback inside a coprocessor backend would be invisible in a profile.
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

    public func dequantise(
        _ view: TensorView, into output: inout MutableTensor
    ) throws(EngineError) {
        throw outOfScope("dequantise \(view.quantisation)")
    }
}
