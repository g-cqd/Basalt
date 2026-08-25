import BasaltCore
import Metal
import Synchronization

/// Flash-attention pipelines, one pair per head dimension, built when a region
/// is compiled.
///
/// **Why these two kernels alone are specialised, and why they are not in the
/// eager table.** Every other kernel here is compiled once at probe time because
/// nothing about it depends on the model. `Flash.metal` does: its output
/// accumulator can only live in registers if the fragment count is a compile-time
/// constant, and that count is the head dimension. So the pipeline is a function
/// of the model's shape rather than of the library, which is exactly what a
/// function constant is for — and a region knows its head dimension when it is
/// compiled, which is once per model rather than once per token.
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
    /// The function constant index `Flash.metal` declares its head dimension at.
    private static let headDimensionIndex = 0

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
            unsafe values.setConstantValue(&head, type: .uint, index: Self.headDimensionIndex)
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
}
