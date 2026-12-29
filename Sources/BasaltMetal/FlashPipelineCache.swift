import AemiKernel
import BasaltCore
import Metal

/// Sendable via a Mutex around the map; MTLLibrary/MTLComputePipelineState are SDK-annotated Sendable already, so no unchecked conformance is needed — the lock also dedupes concurrent builds of the same shape.
final class FlashPipelineCache: Sendable {
    private struct Key: Hashable {
        let kernel: MetalKernel
        let headDimension: Int
    }

    private let library: any MTLLibrary
    private let device: any MTLDevice
    private let entries = Lock<[Key: any MTLComputePipelineState]>([:])

    init(library: any MTLLibrary, device: any MTLDevice) {
        self.library = library
        self.device = device
    }

    /// headDimension 0 means unspecialised (dispatch-time head, threadgroup accumulator) — a value rather than an absence, since an undefined function constant is refused a pipeline outright.
    func pipeline(
        _ kernel: MetalKernel, headDimension: Int
    ) -> (any MTLComputePipelineState)? {
        let key = Key(kernel: kernel, headDimension: headDimension)
        return entries.withLock { entries -> (any MTLComputePipelineState)? in
            if let existing = entries[key] { return existing }
            let values = MTLFunctionConstantValues()
            var head = UInt32(headDimension)
            unsafe values.setConstantValue(
                &head, type: .uint, index: kernel.headDimensionConstantIndex)
            guard
                let function = try? library.makeFunction(
                    name: kernel.rawValue, constantValues: values),
                let pipeline = try? device.makeComputePipelineState(function: function),
                // A specialisation whose register pressure forces the driver below this kernel's dispatch width would produce wrong reductions rather than fail, so it's declined here.
                pipeline.maxTotalThreadsPerThreadgroup >= kernel.threadsPerThreadgroup
            else { return nil }
            entries[key] = pipeline
            return pipeline
        }
    }

    func pair(headDimension: Int) -> MetalStepEncoding.Pipeline? {
        guard
            let float32 = pipeline(.attentionFlashFloat32, headDimension: headDimension),
            let float16 = pipeline(.attentionFlashFloat16, headDimension: headDimension)
        else { return nil }
        return MetalStepEncoding.Pipeline(float32: float32, float16: float16)
    }

    func flashTQPair(headDimension: Int) -> MetalStepEncoding.Pipeline? {
        guard headDimension == 64 || headDimension == 128 || headDimension == 256,
            let tq4 = pipeline(.attentionFlashTQ4, headDimension: headDimension),
            let tq2 = pipeline(.attentionFlashTQ2, headDimension: headDimension)
        else { return nil }
        return MetalStepEncoding.Pipeline(float32: tq4, float16: tq4, tq4: tq4, tq2: tq2)
    }

    func flashKIVIPair(headDimension: Int) -> MetalStepEncoding.Pipeline? {
        guard headDimension > 0, headDimension % 32 == 0, headDimension <= 256,
            let kivi4 = pipeline(.attentionFlashKIVI4, headDimension: headDimension),
            let kivi2 = pipeline(.attentionFlashKIVI2, headDimension: headDimension)
        else { return nil }
        return MetalStepEncoding.Pipeline(float32: kivi4, float16: kivi4, kivi4: kivi4, kivi2: kivi2)
    }

    /// Eight float2 slots per lane over 32 lanes — mirrors SPLIT_MAX_TRIPS (reaches headDimension = 512).
    static let widestSplitHead = 8 * 32 * 2

    /// nil for an odd head (the kernel reads the planes as pairs) or one wider than widestSplitHead.
    func splitPair(headDimension: Int) -> MetalStepEncoding.Pipeline? {
        guard headDimension % 2 == 0, headDimension <= Self.widestSplitHead,
            let float32 = pipeline(.attentionSplitFloat32, headDimension: headDimension),
            let float16 = pipeline(.attentionSplitFloat16, headDimension: headDimension)
        else { return nil }
        let kivi4 =
            headDimension % 32 == 0 ? pipeline(.attentionSplitKIVI4, headDimension: headDimension) : nil
        let kivi2 =
            headDimension % 32 == 0 ? pipeline(.attentionSplitKIVI2, headDimension: headDimension) : nil
        let isTQHead = headDimension == 64 || headDimension == 128 || headDimension == 256
        let tq4 = isTQHead ? pipeline(.attentionSplitTQ4, headDimension: headDimension) : nil
        let tq2 = isTQHead ? pipeline(.attentionSplitTQ2, headDimension: headDimension) : nil
        return MetalStepEncoding.Pipeline(
            float32: float32, float16: float16, kivi4: kivi4, kivi2: kivi2, tq4: tq4, tq2: tq2)
    }

    func flashDecodePair(headDimension: Int) -> MetalStepEncoding.Pipeline? {
        guard headDimension % 2 == 0, headDimension <= Self.widestSplitHead,
            let float32 = pipeline(.flashDecodeFloat32, headDimension: headDimension),
            let float16 = pipeline(.flashDecodeFloat16, headDimension: headDimension)
        else { return nil }
        return MetalStepEncoding.Pipeline(float32: float32, float16: float16)
    }

    /// Single-dispatch fused RoPE + KV-append + online-softmax decode attention pipeline pair.
    func fusedDecodePair(headDimension: Int) -> MetalStepEncoding.Pipeline? {
        guard headDimension % 2 == 0, headDimension <= Self.widestSplitHead,
            let float32 = pipeline(.attentionFusedDecodeFloat32, headDimension: headDimension),
            let float16 = pipeline(.attentionFusedDecodeFloat16, headDimension: headDimension)
        else { return nil }
        return MetalStepEncoding.Pipeline(float32: float32, float16: float16)
    }

    /// Stage-1 fused split-K RoPE + KV-append + Flash-Decoding pipeline pair.
    func fusedDecodeSplitPair(headDimension: Int) -> MetalStepEncoding.Pipeline? {
        guard headDimension % 2 == 0, headDimension <= Self.widestSplitHead,
            let float32 = pipeline(.attentionFusedDecodeSplitFloat32, headDimension: headDimension),
            let float16 = pipeline(.attentionFusedDecodeSplitFloat16, headDimension: headDimension)
        else { return nil }
        return MetalStepEncoding.Pipeline(float32: float32, float16: float16)
    }
}
