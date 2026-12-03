import BasaltCore
import CBasaltAMX
import Foundation

// Only place in this module that spells an AMX instruction: `CBasaltAMX` is imported only in this file, so no other file can even name the entry point — a file-scoped compile error, not a convention. The packer and availability probe are deliberately left ungated because neither issues a coprocessor word.
extension AMXThreadToken {
    // C = A · Wᵀ: `activations` is `rows` rows of `inner` contiguous fp16, `panels` is 128-byte-aligned PackedPanels output, and the result is `rows * columns` fp32 values, row-major.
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
            // Only non-zero status the kernel returns: `aligned_alloc` refused the activation scratch (`rows` rounded to 32 by `inner` rounded to 8, fp16) — reported as the size requested since the remedy is to split by rows.
            let scratch =
                Int((rows + 31) / 32 * 32) * Int((inner + 7) & ~7)
                * TensorDataType.float16.byteWidth
            throw EngineError.allocationTooLarge(requested: scratch, limit: 0)
        }
        return buffer
    }

    // Exact signed int8 × int8 -> int32 GEMM (`C = A · Wᵀ`) via AMX `matint` (`0x8004280004000000`).
    borrowing func multiplyInt8(
        activations: [Int8], panels: borrowing PackedPanels,
        rows: Int32, columns: Int32, inner: Int32, into out: inout [Int32]
    ) throws(EngineError) {
        let status: Int32 = activations.withUnsafeBufferPointer { aBuf in
            out.withUnsafeMutableBufferPointer { cBuf in
                guard let a = aBuf.baseAddress, let c = cBuf.baseAddress else { return Int32(1) }
                return unsafe amx_gemm_int8_packed_bt(
                    a, unsafe panels.base, c, rows, columns, inner, inner, columns)
            }
        }
        guard status == 0 else {
            let scratch = Int((rows + 15) / 16 * 16) * Int((inner + 7) & ~7)
            throw EngineError.allocationTooLarge(requested: scratch, limit: 0)
        }
    }

    borrowing func multiplyInt8Data(
        activations: Data, panels: borrowing PackedPanels,
        rows: Int32, columns: Int32, inner: Int32
    ) throws(EngineError) -> Data {
        var out = [Int32](repeating: 0, count: Int(rows) * Int(columns))
        let status: Int32 = unsafe activations.withUnsafeBytes { raw in
            out.withUnsafeMutableBufferPointer { cBuf in
                guard let a = raw.baseAddress, let c = cBuf.baseAddress else { return Int32(1) }
                return unsafe amx_gemm_int8_packed_bt(
                    a.assumingMemoryBound(to: Int8.self), unsafe panels.base, c,
                    rows, columns, inner, inner, columns)
            }
        }
        guard status == 0 else {
            let scratch = Int((rows + 15) / 16 * 16) * Int((inner + 7) & ~7)
            throw EngineError.allocationTooLarge(requested: scratch, limit: 0)
        }
        var floatData = Data(count: out.count * 4)
        unsafe floatData.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            let dst = unsafe base.assumingMemoryBound(to: Float.self)
            for i in 0 ..< out.count { unsafe dst[i] = Float(out[i]) }
        }
        return floatData
    }
}
