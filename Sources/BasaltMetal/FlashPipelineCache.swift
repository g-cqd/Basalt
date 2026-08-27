import BasaltCore
import Metal
import Synchronization

/// Attention pipelines, one pair per head dimension, built when a region is
/// compiled.
///
/// **Why these four kernels alone are specialised, and why they are not in the
/// eager table.** Every other kernel here is compiled once at probe time because
/// nothing about it depends on the model. `Flash.metal` does: its output
/// accumulator can only live in registers if the fragment count is a compile-time
/// constant, and that count is the head dimension. So the pipeline is a function
/// of the model's shape rather than of the library, which is exactly what a
/// function constant is for — and a region knows its head dimension when it is
/// compiled, which is once per model rather than once per token.
///
/// `attention_split2_*` joined them for the same reason and at a higher price.
/// A runtime trip count does not merely cost a compare: it leaves the unrolled
/// loops with runtime exits, and their `slot`, `score` and `weight` arrays stop
/// being registers and become stack traffic *whatever the knob is set to*. That
/// is what sank the two reverted attempts — the arm with every feature turned
/// off measured 2.9x slower than the kernel it was supposed to be a baseline
/// for, so the whole A/B was run against a straw man. Compile-time or nothing.
///
/// **Memoised because specialising is not free.** Building a specialised pipeline
/// runs the back end again, measured in milliseconds; thirty blocks of a region
/// share one head dimension and every prefill width shares it with them, so the
/// map is hit far more often than it is filled.
///
/// ### Concurrency
/// `Sendable` by holding the map behind a `Mutex`, which is the reason this is a
/// class rather than more fields on ``MetalContext``. `MTLLibrary` and
/// `MTLComputePipelineState` are both annotated `Sendable` by the macOS 27 SDK,
/// so nothing here needs an unchecked conformance; the lock is for the
/// dictionary, and it is held across the build so two regions compiled at once
/// specialise a shape once rather than twice.
final class FlashPipelineCache: Sendable {
    private struct Key: Hashable {
        let kernel: MetalKernel
        let headDimension: Int
    }

    private let library: any MTLLibrary
    private let device: any MTLDevice
    private let entries = Mutex<[Key: any MTLComputePipelineState]>([:])

    init(library: any MTLLibrary, device: any MTLDevice) {
        self.library = library
        self.device = device
    }

    /// The pipeline for `kernel` specialised on `headDimension`.
    ///
    /// - Parameter headDimension: zero for the unspecialised form, which takes
    ///   its head from the dispatch's parameters and keeps the threadgroup
    ///   accumulator. That is a value rather than an absence because a function
    ///   constant left undefined is refused a pipeline outright.
    /// - Returns: `nil` when the device refuses the function or the pipeline,
    ///   which the caller reads as "decline the flash path" rather than as a
    ///   failure — the split reduction is correct at every shape.
    /// - Complexity: O(1) on a hit; one back-end compilation on a miss.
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
                // A specialisation whose register pressure forced the driver
                // below the width this kernel's dispatch geometry needs would
                // produce wrong reductions rather than fail, so it is declined
                // here and the split reduction runs instead.
                pipeline.maxTotalThreadsPerThreadgroup >= kernel.threadsPerThreadgroup
            else { return nil }
            entries[key] = pipeline
            return pipeline
        }
    }

    /// Both element forms of the flash kernel at `headDimension`, or `nil` when
    /// either is refused.
    ///
    /// Both, because a compiled region is handed its cache per call and the
    /// element type it will bring is not known until then.
    ///
    /// - Complexity: O(1) on a hit.
    func pair(headDimension: Int) -> MetalStepEncoding.Pipeline? {
        guard
            let float32 = pipeline(.attentionFlashFloat32, headDimension: headDimension),
            let float16 = pipeline(.attentionFlashFloat16, headDimension: headDimension)
        else { return nil }
        return MetalStepEncoding.Pipeline(float32: float32, float16: float16)
    }

    /// The widest head `attention_split2_*` holds in registers: four `float2`
    /// slots per lane over 32 lanes. Mirrors `SPLIT_MAX_TRIPS`.
    static let widestSplitHead = 4 * 32 * 2

    /// Both element forms of the registered split reduction at `headDimension`,
    /// or `nil` when the shape or the device declines it.
    ///
    /// Declines an odd head — the kernel reads the planes as element pairs, and
    /// an odd width has a lone element at the end with no partner — and one past
    /// ``widestSplitHead``, where the accumulator would not fit its register
    /// array. Both fall back to `attention_split_*`, which is correct at every
    /// shape and is what the engine ran before this kernel existed.
    ///
    /// - Complexity: O(1) on a hit.
    func splitPair(headDimension: Int) -> MetalStepEncoding.Pipeline? {
        guard headDimension % 2 == 0, headDimension <= Self.widestSplitHead,
            let float32 = pipeline(.attentionSplitFloat32, headDimension: headDimension),
            let float16 = pipeline(.attentionSplitFloat16, headDimension: headDimension)
        else { return nil }
        return MetalStepEncoding.Pipeline(float32: float32, float16: float16)
    }
}
