public import BasaltCore
import Foundation
import Metal

/// Sendable implicitly: a value type over MetalContext, which holds only Metal objects the SDK annotates Sendable, and every buffer is created and released inside one synchronous call so nothing mutable is shared.
public struct MetalBackend: ComputeBackend, ProbeableBackend {
    public static let backendIdentifier: BackendIdentifier = "gpu.metal.simdgroup"

    public var identifier: BackendIdentifier { Self.backendIdentifier }
    public let capabilities: BackendCapabilities

    /// Detected Metal hardware tier for this GPU (`metal30`, `metal31BFloat`, or `metal40NAX`).
    public var hardwareTier: MetalHardwareTier { context.hardwareTier }

    let context: MetalContext

    init(context: MetalContext, calibration: CalibrationProfile) {
        self.context = context
        capabilities = BackendCapabilities(
            supportedKinds: [.gemm, .gemv, .dequantise],
            supportedActivationTypes: [.float32, .float16],
            supportedQuantisations: MetalPacking.supported,
            maxWorkingSetBytes: context.workingSetBytes,
            maxAllocationBytes: context.allocationBytes,
            execution: .perDevice,
            preferredThreadCount: 1,
            affinity: .balanced,
            performance: calibration[Self.backendIdentifier]
                ?? .unmeasured(provenance: "no Metal sweep on file for this machine"),
            participation: [.perOperation, .compiledSubgraph])
    }

    public static func probe(calibration: CalibrationProfile) -> BackendAvailability {
        switch MetalContext.make() {
            case .success(let context):
                .available(MetalBackend(context: context, calibration: calibration))
            case .failure(let reason):
                .unavailable(reason: reason)
        }
    }

    public func prewarm(_ operations: [OperationDescriptor]) async throws(EngineError) {}

    /// Runs `body` with the Metal compile knobs configured for two-position speculative verification
    /// (`gemv2_*` shared weight reads and first-token recurrent state checkpointing).
    public static func withTwoPositionVerifyKnobs<T: Sendable>(
        _ body: () async -> T
    ) async -> T {
        await MetalKernel.$projectsTwoPositionsByGEMV.withValue(true) {
            await MetalKernel.$savesStateAfterFirstToken.withValue(true) {
                await body()
            }
        }
    }

    // Unreachable through the dispatcher (absent from supportedKinds); these throw rather than silently falling back to CPU, which would be invisible in a profile.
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
}

extension MetalBackend {
    /// Activations are copied (weights are not) to buy the 16-byte alignment vectorised loads need, and to collapse f16/bf16/f32 inputs to one type.
    static func activationFloat32(_ view: TensorView) throws(EngineError) -> Data {
        var buffer = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &buffer)
        return buffer.bytes
    }

    /// Throws misalignedTensor when a row isn't a whole number of blocks — a straddling row can't be addressed without decoding its neighbour.
    static func rowStride(
        of scheme: QuantisationScheme, inner: Int
    ) throws(EngineError) -> Int {
        let blockSize = scheme.blockElementCount
        guard blockSize > 0, inner % blockSize == 0 else {
            throw EngineError.misalignedTensor(elements: inner, blockSize: blockSize)
        }
        return (inner / blockSize) * scheme.blockByteCount
    }

    /// Distinct from "out of memory": the allocation ceiling differs from the working-set budget, so the caller's remedy is to split by rows.
    func checkAllocation(_ byteCount: Int) throws(EngineError) {
        guard byteCount <= capabilities.maxAllocationBytes else {
            throw EngineError.allocationTooLarge(
                requested: byteCount, limit: capabilities.maxAllocationBytes)
        }
    }
}
