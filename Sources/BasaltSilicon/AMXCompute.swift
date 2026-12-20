import CBasaltAMX
public import Foundation

/// Direct Apple Silicon AMX coprocessor kernels for CPU-side game/engine matrix workloads
/// (skeletal skinning batches, physics solvers, shadow/frustum culling, neural post-processing)
/// with runtime ISA probing (`camx_available`, `camx_has_bf16`, `camx_has_genlut`).
///
/// Each call brackets its own `AMX_SET()` / `AMX_CLR()` on the calling thread and never crosses
/// an `await` point (per Apple Silicon per-thread AMX state rules).
@safe public enum AMXCompute {
    /// Packed 128-byte-aligned weight matrix buffer for repeated AMX GEMM calls.
    /// SAFETY: aligned buffer is populated once during packing before returning and is read-only thereafter until `deinit`.
    @safe public final class PackedMatrix: @unchecked Sendable {
        let base: UnsafeMutableRawPointer
        public let rows: Int
        public let columns: Int
        public let byteCount: Int

        init?(byteCount: Int, rows: Int, columns: Int) {
            let aligned = (byteCount + 127) & ~127
            guard aligned > 0, let ptr = unsafe aligned_alloc(128, aligned) else { return nil }
            unsafe self.base = ptr
            self.rows = rows
            self.columns = columns
            self.byteCount = aligned
        }

        deinit {
            unsafe free(base)
        }
    }

    private static func pack(
        byteCount: Int, rows: Int, inner: Int,
        fill: (UnsafeMutableRawPointer) -> Void
    ) -> PackedMatrix? {
        guard let matrix = PackedMatrix(byteCount: byteCount, rows: rows, columns: inner) else {
            return nil
        }
        unsafe fill(matrix.base)
        return matrix
    }

    /// Packs row-major `[rows, inner]` FP16 weights for `gemmFP16`.
    // @dl:accept -- distinct C entry points (`amx_pack_bt` vs `amx_pack_bf16_bt`) with different pointer element types
    public static func packFP16(weights: [UInt16], rows: Int, inner: Int) -> PackedMatrix? {
        unsafe pack(
            byteCount: Int(amx_packed_operand_bytes(Int32(rows), Int32(inner))),
            rows: rows, inner: inner
        ) { dst in
            weights.withUnsafeBufferPointer { buf in
                guard let ptr = buf.baseAddress else { return }
                unsafe ptr.withMemoryRebound(to: Float16.self, capacity: weights.count) { f16Ptr in
                    unsafe amx_pack_bt(f16Ptr, dst, Int32(rows), Int32(inner), Int32(inner))
                }
            }
        }
    }

    /// Packs row-major `[rows, inner]` BF16 weights (`UInt16` bit patterns) for `gemmBF16`.
    public static func packBF16(weights: [UInt16], rows: Int, inner: Int) -> PackedMatrix? {
        unsafe pack(
            byteCount: Int(amx_packed_operand_bytes(Int32(rows), Int32(inner))),
            rows: rows, inner: inner
        ) { dst in
            weights.withUnsafeBufferPointer { buf in
                guard let ptr = buf.baseAddress else { return }
                unsafe amx_pack_bf16_bt(ptr, dst, Int32(rows), Int32(inner), Int32(inner))
            }
        }
    }

    /// Packs row-major `[rows, inner]` 4-bit weights (2 nibbles/byte: lo=even col, hi=odd col)
    /// for fused AMX `genlut` mode 13 + `matint` (`s8 -> s32`) GEMM.
    public static func packQ4Int8(weights: Data, rows: Int, inner: Int) -> PackedMatrix? {
        unsafe pack(
            byteCount: Int(amx_packed_q4_int8_b_bytes(Int32(rows), Int32(inner))),
            rows: rows, inner: inner
        ) { dst in
            unsafe weights.withUnsafeBytes { raw in
                guard let ptr = unsafe raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                    return
                }
                unsafe amx_pack_q4_int8_bt(ptr, dst, Int32(rows), Int32(inner), Int32(inner / 2))
            }
        }
    }

    private static func runFloatGemm(
        available: Bool, label: String, activations: [UInt16], packedWeights: PackedMatrix, m: Int,
        kernel: (
            UnsafePointer<UInt16>, UnsafeMutableRawPointer, UnsafeMutablePointer<Float>,
            Int32, Int32, Int32
        ) -> Int32
    ) throws(SiliconError) -> [Float] {
        guard available else { throw .executionFailed("\(label) unavailable on host") }
        let n = packedWeights.rows
        let k = packedWeights.columns
        var out = [Float](repeating: 0, count: m * n)
        let rc: Int32 = activations.withUnsafeBufferPointer { aBuf in
            out.withUnsafeMutableBufferPointer { cBuf in
                guard let a = aBuf.baseAddress, let c = cBuf.baseAddress else { return 1 }
                return unsafe kernel(a, packedWeights.base, c, Int32(m), Int32(n), Int32(k))
            }
        }
        guard rc == 0 else { throw .executionFailed("\(label) failed (\(rc))") }
        return out
        // @dl:accept -- distinct AMX FP16 and BF16 public entry points delegating to runFloatGemm
    }

    /// Native AMX FP16 × FP16 -> FP32 GEMM (`C[m, n] = A[m, k] @ W[n, k]^T`).
    // @dl:accept -- distinct C entry points (`amx_gemm_fp16_packed_bt` vs `amx_gemm_bf16_packed_bt`) with different hardware availability probes
    public static func gemmFP16(
        activations: [UInt16], packedWeights: PackedMatrix, m: Int
    ) throws(SiliconError) -> [Float] {
        try unsafe runFloatGemm(
            available: camx_available(), label: "amx_gemm_fp16",
            activations: activations, packedWeights: packedWeights, m: m
        ) { a, w, c, m32, n32, k32 in
            unsafe a.withMemoryRebound(to: Float16.self, capacity: activations.count) { f16A in
                unsafe amx_gemm_fp16_packed_bt(f16A, w, c, m32, n32, k32, k32, n32)
            }
        }
    }

    /// Native AMX BF16 × BF16 -> FP32 GEMM (`matfp` mode 1, Apple M2/M3+).
    public static func gemmBF16(
        activations: [UInt16], packedWeights: PackedMatrix, m: Int
    ) throws(SiliconError) -> [Float] {
        try unsafe runFloatGemm(
            available: camx_has_bf16(), label: "amx_gemm_bf16",
            activations: activations, packedWeights: packedWeights, m: m
        ) { a, w, c, m32, n32, k32 in
            unsafe amx_gemm_bf16_packed_bt(a, w, c, m32, n32, k32, k32, n32)
        }
    }

    /// Fused AMX `genlut` mode 13 + `matint` (`s8 -> s32`) Q4 × INT8 -> INT32 GEMM (M1/M2/M3).
    public static func gemmQ4Int8(
        activations: [Int8], packedWeights: PackedMatrix, lut16: [Int8]? = nil, m: Int
    ) throws(SiliconError) -> [Int32] {
        guard camx_has_genlut() else { throw .executionFailed("AMX GENLUT unavailable on host") }
        let n = packedWeights.rows
        var out = [Int32](repeating: 0, count: m * n)
        let rc: Int32 = activations.withUnsafeBufferPointer { aBuf in
            out.withUnsafeMutableBufferPointer { cBuf in
                guard let a = aBuf.baseAddress, let c = cBuf.baseAddress else { return 1 }
                return unsafe callQ4Int8Kernel(
                    a: a, packedWeights: packedWeights, lut16: lut16, c: c, m: Int32(m))
            }
        }
        guard rc == 0 else { throw .executionFailed("amx_gemm_q4_int8 failed (\(rc))") }
        return out
    }

    private static func callQ4Int8Kernel(
        a: UnsafePointer<Int8>, packedWeights: PackedMatrix, lut16: [Int8]?,
        c: UnsafeMutablePointer<Int32>, m: Int32
    ) -> Int32 {
        let n = Int32(packedWeights.rows)
        let k = Int32(packedWeights.columns)
        if let lut = lut16 {
            return lut.withUnsafeBufferPointer { lBuf in
                unsafe amx_gemm_q4_int8_packed_bt(
                    a, unsafe packedWeights.base, lBuf.baseAddress, c, m, n, k, k, n)
            }
        }
        return unsafe amx_gemm_q4_int8_packed_bt(
            a, unsafe packedWeights.base, nil, c, m, n, k, k, n)
    }
}
