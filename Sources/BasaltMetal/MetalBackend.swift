import BasaltCore
import Foundation
import Metal

/// The GPU backend: `simdgroup_matrix` GEMM for prefill, dequantise-in-register
/// GEMV for decode.
///
/// **What this backend is for.** The only other compute path in this package is
/// a correctness oracle whose calibration entry admits it runs two orders of
/// magnitude below the machine — an fp32 decode GEMV at 3072x3072 takes 11.0 ms
/// against the 0.6 ms the memory roof allows. Worse, it *inverts*: the same GEMV
/// in Q4_K moves 3.6x fewer weight bytes and takes longer, 15 ms against 11,
/// because unpacking a weight row into scratch costs more than the bytes it
/// saves. An engine whose quantised path is slower than its dense one has not
/// paid for quantisation; it has bought a smaller file and a slower model.
///
/// Both halves of that are addressed here and neither is addressed by porting
/// the oracle. Prefill moves onto the matrix instructions, which measured 4.8x
/// the register-tiled kernel on this GPU. Decode stops materialising: every
/// packing is decoded inside the loop that consumes it, in registers, so a Q4_K
/// row costs its 4.5 bits per weight of bandwidth and nothing more.
///
/// **What it does not do one operation at a time.** Normalisation, softmax,
/// rotary embedding and activation are absent from
/// ``BackendCapabilities/supportedKinds``, so the dispatcher never routes them
/// here as primitives. That is a scope statement, not a limitation of the
/// device: those are cheap elementwise kernels whose cost at decode is dominated
/// by the submission floor — since measured at 145–193 µs per round trip — and
/// shipping them individually would add four round trips per layer to save
/// arithmetic that was never the bottleneck.
///
/// They exist as *encoders inside a shared command buffer* instead, which is the
/// second level this backend now participates at: see `MetalGraphBackend.swift`,
/// where the same 211 kernels a decode step issues cost 0.47 ms as one
/// submission against 25.9 ms as 211.
///
/// ### Concurrency
/// A value type over ``MetalContext``, which holds only Metal objects the SDK
/// annotates `Sendable`. Every buffer is created and released inside one
/// synchronous call, so nothing mutable is shared and the type is `Sendable`
/// implicitly. It reports ``BackendCapabilities/preferredThreadCount`` of 1
/// because the device has one queue: extra host threads add submissions, not
/// throughput.
public struct MetalBackend: ComputeBackend, ProbeableBackend {
    /// Matches the calibration key already on file for this kernel family, so
    /// the numbers measured by `/tmp/mlceiling`'s `gemm_f16_simd` and the
    /// numbers this backend produces describe the same thing.
    public static let backendIdentifier: BackendIdentifier = "gpu.metal.simdgroup"

    public var identifier: BackendIdentifier { Self.backendIdentifier }
    public let capabilities: BackendCapabilities

    let context: MetalContext

    init(context: MetalContext, calibration: CalibrationProfile) {
        self.context = context
        capabilities = BackendCapabilities(
            supportedKinds: [.gemm, .gemv, .dequantise],
            supportedActivationTypes: [.float32, .float16],
            supportedQuantisations: MetalPacking.supported,
            // Read from the device rather than assumed. On the machine this was
            // written for they are 13.00 GiB and 8.888 GiB, and they genuinely
            // differ: a weight matrix between the two fits in memory and still
            // cannot be one buffer.
            maxWorkingSetBytes: context.workingSetBytes,
            maxAllocationBytes: context.allocationBytes,
            execution: .perDevice,
            preferredThreadCount: 1,
            // Neither regime, deliberately: this backend carries the
            // compute-bound prefill path *and* the bandwidth-bound decode path,
            // and affinity only breaks ties the roofline has already priced
            // equal. Claiming `computeBound` would bias it away from the decode
            // work its quantised kernels exist for.
            affinity: .balanced,
            performance: calibration[Self.backendIdentifier]
                ?? .unmeasured(provenance: "no Metal sweep on file for this machine"),
            // Both levels. The primitives above are what prefill wants — 211
            // round trips are 4% of a compute-bound 795-token pass — and the
            // compiled region is what decode wants, where the same 211 are 95%.
            participation: [.perOperation, .compiledSubgraph])
    }

    /// Asks the system for a device and compiles every kernel.
    ///
    /// Returns ``BackendAvailability/unavailable(reason:)`` naming what was
    /// checked — a missing device, a missing metallib, a kernel the library does
    /// not contain, a pipeline the driver refused — and never traps. A headless
    /// build machine, a VM without a GPU, and a metallib that failed to compile
    /// are all diagnosable from the string alone.
    ///
    /// - Complexity: O(*k*) in kernels; a few milliseconds, once.
    public static func probe(calibration: CalibrationProfile) -> BackendAvailability {
        switch MetalContext.make() {
        case .success(let context):
            .available(MetalBackend(context: context, calibration: calibration))
        case .failure(let reason):
            .unavailable(reason: reason)
        }
    }

    /// Nothing to do: every pipeline is compiled in ``probe(calibration:)``.
    ///
    /// Stated explicitly rather than left to the protocol's default so the
    /// absence is a decision on the record. The hook exists for backends whose
    /// first call costs orders of magnitude more than their steady state —
    /// an `.mlmodelc` load, an MPSGraph executable per shape. This one has no
    /// such cost because it refuses to exist until its kernels compile.
    public func prewarm(_ operations: [OperationDescriptor]) async throws(EngineError) {}

    // MARK: - Primitives this backend does not offer
    //
    // Absent from `supportedKinds`, so the dispatcher never routes them and
    // these are unreachable through it. They throw rather than fall back,
    // because a silent CPU fallback inside a GPU backend would be invisible in
    // a profile and would cost 20x with nothing to point at.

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

// MARK: - Shared helpers

extension MetalBackend {
    /// Copies `view` into a fresh fp32 array on the host.
    ///
    /// Activations only, and the asymmetry is deliberate: weights are wrapped
    /// with ``MetalContext/withDeviceBuffer(_:_:)`` and never copied, while
    /// activations — one row at decode, tens of kilobytes against megabytes of
    /// weights — are copied to buy the 16-byte alignment the vectorised loads
    /// need and to collapse f16, bf16 and f32 inputs to the single type the
    /// quantised kernels read.
    ///
    /// - Complexity: O(*n*) in activation elements.
    static func activationFloat32(_ view: TensorView) throws(EngineError) -> Data {
        var buffer = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &buffer)
        return buffer.bytes
    }

    /// Bytes between one weight row and the next.
    ///
    /// - Throws: ``EngineError/misalignedTensor(elements:blockSize:)`` when a row
    ///   is not a whole number of blocks, because a row that straddles a block
    ///   cannot be addressed without decoding its neighbour.
    /// - Complexity: O(1).
    static func rowStride(
        of scheme: QuantisationScheme, inner: Int
    ) throws(EngineError) -> Int {
        let blockSize = scheme.blockElementCount
        guard blockSize > 0, inner % blockSize == 0 else {
            throw EngineError.misalignedTensor(elements: inner, blockSize: blockSize)
        }
        return (inner / blockSize) * scheme.blockByteCount
    }

    /// Refuses a buffer the device cannot allocate in one piece.
    ///
    /// The two ceilings differ — 8.888 GiB in one allocation against a 13.00 GiB
    /// working set on this machine — so this is a real refusal rather than a
    /// restatement of "out of memory", and the caller's remedy is to split by
    /// rows with ``TensorView/rows(_:)`` rather than to free something.
    ///
    /// - Complexity: O(1).
    func checkAllocation(_ byteCount: Int) throws(EngineError) {
        guard byteCount <= capabilities.maxAllocationBytes else {
            throw EngineError.allocationTooLarge(
                requested: byteCount, limit: capabilities.maxAllocationBytes)
        }
    }
}
