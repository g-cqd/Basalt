import BasaltCore
import CBasaltAMX
import Foundation

/// The only place in this module that names an entry point which issues an AMX
/// instruction.
///
/// **Why a whole file for one function.** Swift's imports are *file-scoped*: a
/// symbol from `CBasaltAMX` is visible only in files that import it. So keeping
/// the microkernel behind a method on ``AMXThreadToken``, in the one file that
/// imports the C module for it, means no other file in ``BasaltAMX`` can even
/// spell a call to it — not "should not", *cannot*. That is what turns the
/// threading rule from a comment into a compile error, and it is the difference
/// between a convention and a structure.
///
/// The other two C entry points this module uses are deliberately *not* gated,
/// because they issue no coprocessor word: ``PackedWeightCache`` calls the packer,
/// which is NEON loads, `vtrn` and stores, and ``AMXBackend`` calls the
/// availability probe, which brackets its own trap. Gating either would suggest
/// they carry a hazard they do not have, and would push the weight gather onto
/// the one thread that should be multiplying.
extension AMXThreadToken {
    /// `C = A · Wᵀ` with `W` already gathered into panels, on the coprocessor.
    ///
    /// - Parameters:
    ///   - activations: `rows` rows of `inner`, contiguous fp16.
    ///   - panels: the weights from ``PackedPanels``, 128-byte aligned.
    /// - Returns: `rows * columns` fp32 values, row-major.
    /// - Throws: ``EngineError/allocationTooLarge(requested:limit:)`` when the
    ///   kernel cannot allocate the scratch it packs the activations into. That
    ///   is `rows` rounded up to 32, by `inner` rounded up to 8, in fp16 — tens
    ///   of kilobytes at decode shapes, so the failure is real memory pressure
    ///   rather than a programming error.
    /// - Complexity: O(*rows* · *columns* · *inner*) on the coprocessor, plus
    ///   O(*rows* · *inner*) to gather the activation panel.
    borrowing func multiply(
        activations: Data, panels: borrowing PackedPanels,
        rows: Int32, columns: Int32, inner: Int32
    ) throws(EngineError) -> Data {
        var buffer = Data(count: Int(rows) * Int(columns) * TensorDataType.float32.byteWidth)
        let status: Int32 = unsafe buffer.withUnsafeMutableBytes { destination in
            unsafe activations.withUnsafeBytes { source in
                guard let a = source.baseAddress, let c = destination.baseAddress else {
                    return Int32(1)
                }
                return unsafe amx_gemm_fp16_packed_bt(
                    a.assumingMemoryBound(to: Float16.self), unsafe panels.base,
                    c.assumingMemoryBound(to: Float.self),
                    rows, columns, inner, inner, columns)
            }
        }
        guard status == 0 else {
            // The only non-zero status the kernel returns: `aligned_alloc`
            // refused the activation panel. Reported as the size that was asked
            // for rather than as a generic failure, because the remedy is to
            // split the request by rows.
            let scratch = Int((rows + 31) / 32 * 32) * Int((inner + 7) & ~7)
                * TensorDataType.float16.byteWidth
            throw EngineError.allocationTooLarge(requested: scratch, limit: 0)
        }
        return buffer
    }
}
