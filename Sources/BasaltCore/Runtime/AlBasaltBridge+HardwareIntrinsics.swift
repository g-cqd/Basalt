#if canImport(al_bundle)
    internal import al_bundle
#endif

/// Wave P9 hardware-accelerated `CAlBasalt` exports (`al 0.115.0+w115`, RUP-verified):
/// `SDOT`/`TBL` quantized dot products, `FEAT_I8MM` `SMMLA` 2×2 tile, `FEAT_FHM` `FMLAL`/`FMLAL2` FP16 dot,
/// `FEAT_BF16` `BFDOT`, `TBL4` 64-byte register-file LUT (`20.5 GB/s`), and ARMv8 hardware `SHA-256`.
extension AlBasaltBridge {
    /// Fused `Q8_0 × Q8_0` integer dot product via ARM64 `SDOT.4S` (`5.75×` faster than Swift `-O`).
    public static func dotQ8ZeroQ8Zero(_ aQ8: [UInt8], _ bQ8: [UInt8], blocks: Int) -> Float? {
        #if canImport(al_bundle)
            guard let reqBytes = checkedByteCount(blocks, stride: 34),
                aQ8.count >= reqBytes, bQ8.count >= reqBytes
            else { return nil }
            return aQ8.withUnsafeBufferPointer { aBuf in
                bQ8.withUnsafeBufferPointer { bBuf in
                    // SAFETY: `aBuf` and `bBuf` are valid for at least `reqBytes` (`blocks * 34`) bytes.
                    unsafe al_basalt_dot_q8_0_q8_0_f32(
                        aBuf.baseAddress, reqBytes, bBuf.baseAddress, reqBytes, blocks)
                }
            }
        #else
            return nil
        #endif
    }

    /// Fused `Q4_0 × Q8_0` integer dot product via ARM64 `TBL.16B` + `SDOT.4S` (`5.94×` faster than Swift `-O`).
    public static func dotQ4ZeroQ8Zero(_ wQ4: [UInt8], _ xQ8: [UInt8], blocks: Int) -> Float? {
        #if canImport(al_bundle)
            guard let wBytes = checkedByteCount(blocks, stride: 18),
                let xBytes = checkedByteCount(blocks, stride: 34),
                wQ4.count >= wBytes, xQ8.count >= xBytes
            else { return nil }
            return wQ4.withUnsafeBufferPointer { wBuf in
                xQ8.withUnsafeBufferPointer { xBuf in
                    // SAFETY: `wBuf` (`>= wBytes`) and `xBuf` (`>= xBytes`) remain valid for this call.
                    unsafe al_basalt_dot_q4_0_q8_0_f32(
                        wBuf.baseAddress, wBytes, xBuf.baseAddress, xBytes, blocks)
                }
            }
        #else
            return nil
        #endif
    }

    /// `FEAT_I8MM` `2×2` signed INT8 GEMM micro-tile (`outC[0..3] = [a0·b0, a0·b1, a1·b0, a1·b1]`).
    public static func gemmI8Smmla2x2(
        aRow0: [UInt8], aRow1: [UInt8], bRow0: [UInt8], bRow1: [UInt8], kCols: Int
    ) -> [Int32]? {
        #if canImport(al_bundle)
            guard kCols > 0, aRow0.count >= kCols, aRow1.count >= kCols,
                bRow0.count >= kCols, bRow1.count >= kCols
            else { return nil }
            var out = [Int32](repeating: 0, count: 4)
            var outLen = 0
            let rc: Int32 = aRow0.withUnsafeBufferPointer { a0 in
                aRow1.withUnsafeBufferPointer { a1 in
                    bRow0.withUnsafeBufferPointer { b0 in
                        bRow1.withUnsafeBufferPointer { b1 in
                            out.withUnsafeMutableBufferPointer { o in
                                // SAFETY: All 4 input buffers have `>= kCols` bytes; `o` is a distinct 4-element
                                // output buffer; `al` writes `4` `Int32` values and records `outLen == 4`.
                                unsafe al_basalt_gemm_i8_smmla_2x2(
                                    a0.baseAddress, kCols, a1.baseAddress, kCols,
                                    b0.baseAddress, kCols, b1.baseAddress, kCols,
                                    kCols, o.baseAddress, 4, &outLen)
                            }
                        }
                    }
                }
            }
            return (rc == 1 && outLen == 4) ? out : nil
        #else
            return nil
        #endif
    }

    /// `FEAT_FHM` fused FP16×FP16 → FP32 dot product (`FMLAL` + `FMLAL2`, `7.97×` faster than Swift `-O`).
    public static func dotF16Packed(_ aBytes: [UInt8], _ bBytes: [UInt8], count: Int) -> Float? {
        #if canImport(al_bundle)
            guard let reqBytes = checkedByteCount(count, stride: 2),
                aBytes.count >= reqBytes, bBytes.count >= reqBytes
            else { return nil }
            return aBytes.withUnsafeBufferPointer { aBuf in
                bBytes.withUnsafeBufferPointer { bBuf in
                    // SAFETY: `aBuf` and `bBuf` hold at least `reqBytes` (`count * 2`) bytes for this call.
                    unsafe al_basalt_dot_f16_packed_f32(
                        aBuf.baseAddress, reqBytes, bBuf.baseAddress, reqBytes, count)
                }
            }
        #else
            return nil
        #endif
    }

    /// `FEAT_BF16` fused BF16×BF16 → FP32 dot product (`BFDOT`, `5.24×` faster than Swift `-O`).
    public static func dotBF16Packed(_ aBytes: [UInt8], _ bBytes: [UInt8], count: Int) -> Float? {
        #if canImport(al_bundle)
            guard let reqBytes = checkedByteCount(count, stride: 2),
                aBytes.count >= reqBytes, bBytes.count >= reqBytes
            else { return nil }
            return aBytes.withUnsafeBufferPointer { aBuf in
                bBytes.withUnsafeBufferPointer { bBuf in
                    // SAFETY: `aBuf` and `bBuf` hold at least `reqBytes` (`count * 2`) bytes for this call.
                    unsafe al_basalt_dot_bf16_packed_f32(
                        aBuf.baseAddress, reqBytes, bBuf.baseAddress, reqBytes, count)
                }
            }
        #else
            return nil
        #endif
    }

    /// 64-byte hardware `Simd16<u8>.tbl4` register-file lookup (`20.5 GB/s`, `12.44×` faster than Swift `-O`).
    @discardableResult
    public static func lut64(
        table64: [UInt8], indices: [UInt8], count: Int, into output: inout [UInt8]
    ) -> Bool {
        #if canImport(al_bundle)
            guard table64.count >= 64, count >= 0, indices.count >= count, output.count >= count else { return false }
            if count == 0 { return true }
            var outLen = 0
            let rc: Int32 = table64.withUnsafeBufferPointer { tBuf in
                indices.withUnsafeBufferPointer { iBuf in
                    output.withUnsafeMutableBufferPointer { oBuf in
                        // SAFETY: `tBuf` (`>= 64`), `iBuf` (`>= count`), and `oBuf` (`>= count`) are distinct
                        // buffers alive for this synchronous call; `al` writes `count` bytes and sets `outLen`.
                        unsafe al_basalt_lut64(
                            tBuf.baseAddress, 64, iBuf.baseAddress, count,
                            oBuf.baseAddress, count, &outLen, count)
                    }
                }
            }
            return rc == 1 && outLen == count
        #else
            return false
        #endif
    }

    /// ARMv8 hardware `SHA-256` (`sha256h`/`sha256h2`/`sha256su0`/`sha256su1`, `2.17 GB/s`, `proven mod` CT).
    public static func sha256(_ bytes: [UInt8]) -> [UInt8]? {
        #if canImport(al_bundle)
            var out = [UInt8](repeating: 0, count: 32)
            var outLen = 0
            let rc: Int32 = bytes.withUnsafeBufferPointer { inBuf in
                out.withUnsafeMutableBufferPointer { outBuf in
                    // SAFETY: `inBuf` and `outBuf` (`32` bytes) are distinct buffers alive for this call.
                    unsafe al_basalt_sha256(inBuf.baseAddress, inBuf.count, outBuf.baseAddress, 32, &outLen)
                }
            }
            return (rc == 1 && outLen == 32) ? out : nil
        #else
            return nil
        #endif
    }
}
