import Foundation

#if canImport(al_bundle)
    internal import al_bundle
#endif

/// Bit-exact CPU dequantisers for 2026 OCP/NVIDIA microscaling FP4 (`MXFP4`, `NVFP4`) and ternary (`TQ1_0`, `TQ2_0`)
/// block formats, matching `ggml/src/ggml-quants.c` and `ggml-impl.h`.
/// On Apple platforms, delegates zero-copy directly to the formally proved `al` `CAlBasalt` kernels (`37` RUP proofs).
extension BlockDequantiser {
    /// E2M1 FP4 values (doubled, matching `kvalues_fp4` in `ggml-common.h`).
    private static let fp4DoubledValues: [Float] = [
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    ]

    /// `ggml_e8m0_to_fp32_half`: returns `0.5 * 2^(x - 127)` so multiplying by `fp4DoubledValues` yields exact E2M1 × 2^(e-127).
    @inline(__always)
    static func e8m0ToFloatHalf(_ x: UInt8) -> Float {
        let bits: UInt32
        if x < 2 {
            bits = 0x0020_0000 << UInt32(x)
        } else {
            bits = UInt32(x - 1) << 23
        }
        return Float(bitPattern: bits)
    }

    /// `ggml_ue4m3_to_fp32`: unsigned 4-bit exponent (bias 7), 3-bit mantissa, scaled by 0.5 for `fp4DoubledValues`.
    @inline(__always)
    static func ue4m3ToFloatHalf(_ x: UInt8) -> Float {
        if x == 0 || x == 0x7F { return 0 }
        let exp = Int((x >> 3) & 0x0F)
        let man = Int(x & 0x07)
        let raw: Float =
            if exp == 0 {
                ldexpf(Float(man), -9)
            } else {
                ldexpf(1.0 + Float(man) / 8.0, Int32(exp - 7))
            }
        return raw * 0.5
    }

    /// `block_mxfp4`: `{ uint8 e; uint8 qs[16]; }`, 17 bytes for 32 elements.
    /// Low nibbles fill elements `0..<16`, high nibbles fill `16..<32` (matching `dequantize_row_mxfp4`).
    static func dequantiseMXFP4(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        #if canImport(al_bundle)
            if blocks > 0, blocks <= 131_072 {
                let ok: Bool = source.withUnsafeBytes { sRaw in
                    destination.withUnsafeMutableBufferPointer { dBuf in
                        guard let sPtr = unsafe sRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                            let dPtr = dBuf.baseAddress
                        else { return false }
                        var outLen = 0
                        return unsafe al_basalt_dequant_mxfp4_f32(
                            sPtr, sRaw.count, dPtr, dBuf.count, &outLen, blocks) == 1
                    }
                }
                if ok { return }
            }
        #endif
        for block in 0 ..< blocks {
            let base = block * 17
            let d = e8m0ToFloatHalf(byte(source, base))
            let out = block * 32
            for j in 0 ..< 16 {
                let packed = byte(source, base + 1 + j)
                destination[out + j] = fp4DoubledValues[Int(packed & 0x0F)] * d
                destination[out + 16 + j] = fp4DoubledValues[Int(packed >> 4)] * d
            }
        }
    }

    /// `block_nvfp4`: `{ uint8 d[4]; uint8 qs[32]; }`, 36 bytes for 64 elements (four 16-element UE4M3 sub-blocks).
    static func dequantiseNVFP4(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        #if canImport(al_bundle)
            if blocks > 0, blocks <= 65_536 {
                let ok: Bool = source.withUnsafeBytes { sRaw in
                    destination.withUnsafeMutableBufferPointer { dBuf in
                        guard let sPtr = unsafe sRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                            let dPtr = dBuf.baseAddress
                        else { return false }
                        var outLen = 0
                        return unsafe al_basalt_dequant_nvfp4_f32(
                            sPtr, sRaw.count, dPtr, dBuf.count, &outLen, blocks) == 1
                    }
                }
                if ok { return }
            }
        #endif
        for block in 0 ..< blocks {
            let base = block * 36
            let out = block * 64
            for sub in 0 ..< 4 {
                let d = ue4m3ToFloatHalf(byte(source, base + sub))
                let qsBase = base + 4 + sub * 8
                let subOut = out + sub * 16
                for j in 0 ..< 8 {
                    let packed = byte(source, qsBase + j)
                    destination[subOut + j] = fp4DoubledValues[Int(packed & 0x0F)] * d
                    destination[subOut + 8 + j] = fp4DoubledValues[Int(packed >> 4)] * d
                }
            }
        }
    }

    /// `block_tq1_0`: `{ uint8 qs[48]; uint8 qh[4]; half d; }`, 54 bytes for 256 ternary elements.
    static func dequantiseTQ1_0(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        #if canImport(al_bundle)
            if blocks > 0, blocks <= 16_384 {
                let ok: Bool = source.withUnsafeBytes { sRaw in
                    destination.withUnsafeMutableBufferPointer { dBuf in
                        guard let sPtr = unsafe sRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                            let dPtr = dBuf.baseAddress
                        else { return false }
                        var outLen = 0
                        return unsafe al_basalt_dequant_tq1_0_f32(
                            sPtr, sRaw.count, dPtr, dBuf.count, &outLen, blocks) == 1
                    }
                }
                if ok { return }
            }
        #endif
        let pow3: [UInt8] = [1, 3, 9, 27, 81]
        for block in 0 ..< blocks {
            let base = block * 54
            let d = half(source, base + 52)
            var out = block * 256
            // First 32 bytes of qs -> 5 × 32 = 160 weights.
            for n in 0 ..< 5 {
                let mult = pow3[n]
                for m in 0 ..< 32 {
                    let q = byte(source, base + m) &* mult
                    let xi = Int((UInt16(q) * 3) >> 8)
                    destination[out] = Float(xi - 1) * d
                    out += 1
                }
            }
            // Next 16 bytes of qs -> 5 × 16 = 80 weights.
            for n in 0 ..< 5 {
                let mult = pow3[n]
                for m in 0 ..< 16 {
                    let q = byte(source, base + 32 + m) &* mult
                    let xi = Int((UInt16(q) * 3) >> 8)
                    destination[out] = Float(xi - 1) * d
                    out += 1
                }
            }
            // 4 bytes of qh -> 4 × 4 = 16 weights.
            for n in 0 ..< 4 {
                let mult = pow3[n]
                for j in 0 ..< 4 {
                    let q = byte(source, base + 48 + j) &* mult
                    let xi = Int((UInt16(q) * 3) >> 8)
                    destination[out] = Float(xi - 1) * d
                    out += 1
                }
            }
        }
    }

    /// `block_tq2_0`: `{ uint8 qs[64]; half d; }`, 66 bytes for 256 ternary elements.
    static func dequantiseTQ2_0(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        #if canImport(al_bundle)
            if blocks > 0, blocks <= 16_384 {
                let ok: Bool = source.withUnsafeBytes { sRaw in
                    destination.withUnsafeMutableBufferPointer { dBuf in
                        guard let sPtr = unsafe sRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                            let dPtr = dBuf.baseAddress
                        else { return false }
                        var outLen = 0
                        return unsafe al_basalt_dequant_tq2_0_f32(
                            sPtr, sRaw.count, dPtr, dBuf.count, &outLen, blocks) == 1
                    }
                }
                if ok { return }
            }
        #endif
        for block in 0 ..< blocks {
            let base = block * 66
            let d = half(source, base + 64)
            var out = block * 256
            for chunk in stride(from: 0, to: 64, by: 32) {
                for shift in 0 ..< 4 {
                    for m in 0 ..< 32 {
                        let q = Int((byte(source, base + chunk + m) >> (shift * 2)) & 0x03)
                        destination[out] = Float(q - 1) * d
                        out += 1
                    }
                }
            }
        }
    }
}
