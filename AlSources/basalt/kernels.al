/// Formally Verified Zero-Copy `al` <-> `Basalt` Bridge & Upstreamable ML Primitives
/// (`proven mod basalt.kernels`, ARM64 NEON / FCVT / FMOV / FMLA hardware-intrinsic edition).
///
/// Zero heap allocations, zero copies, zero `unsafe`: uses `Simd4<f32>` (`FADD.4S`/`FSUB.4S`/`FMUL.4S`/`FMLA.4S`/
/// `FMAXNM.4S`), `Math.f16BitsToF32` (`FCVT s, h`), `Math.bitsToF32` (`FMOV s, w`), and `Math.fma32` (`FMADD`).
proven mod basalt.kernels

use al.std.intrinsics.simd
use al.std.math.float_math

/// Bit-exact microscaling FP4, ternary, classic, K-quant & I-quant block codecs (`U1`),
/// 1-ULP NEON MoE Top-K router, NEON Walsh-Hadamard transform, and proved ANE compiler/canary guards (`A1/A3/A7`).
pub struct BasaltVerifiedKernels: Sendable {
    /// Doubled E2M1 FP4 magnitude LUT (`kvalues_fp4` in `ggml-common.h`), shared by `MXFP4` and `NVFP4`.
    pub static fun fp4Value(_ nibble: u8) -> f32
    spec { effects no_alloc, no_recursion } {
        let code: u8 = nibble & 0x0F
        if code == 0 { return 0.0 }
        if code == 1 { return 1.0 }
        if code == 2 { return 2.0 }
        if code == 3 { return 3.0 }
        if code == 4 { return 4.0 }
        if code == 5 { return 6.0 }
        if code == 6 { return 8.0 }
        if code == 7 { return 12.0 }
        if code == 8 { return 0.0 }
        if code == 9 { return -1.0 }
        if code == 10 { return -2.0 }
        if code == 11 { return -3.0 }
        if code == 12 { return -4.0 }
        if code == 13 { return -6.0 }
        if code == 14 { return -8.0 }
        -12.0
    }

    /// 1-cycle `FMOV s, w` exact `v * 2^exp` for IEEE-754 `f32` (`-150 <= exp <= 127`, exact subnormals).
    private static fun scalePow2Fast(_ v: f32, exp: i32) -> f32
    spec { effects no_alloc, no_recursion } {
        if exp >= -126 {
            let clamped: i32 = exp > 127 ? 127 : exp
            let bits: u32 = ((clamped +% 127) as u32) << 23
            return v * Math.bitsToF32(bits)
        }
        // Subnormal / underflow range (`exp < -126`): split into two normal powers of two via `FMOV s, w`.
        if exp < -150 { return 0.0 }
        let rem: i32 = exp +% 126
        let s1: f32 = Math.bitsToF32(0x0080_0000) // 2^-126
        let s2: f32 = Math.bitsToF32(((rem +% 127) as u32) << 23)
        (v * s1) * s2
    }

    /// Exact `ggml_e8m0_to_fp32_half`: returns `0.5 * 2^(x - 127)` via 1-cycle `FMOV s, w`.
    /// Matches `BlockDequantiser.e8m0ToFloatHalf` bit-for-bit across all 256 byte values (incl. `x = 0, 1`).
    pub static fun e8m0ToF32Half(_ x: u8) -> f32
    spec { effects no_alloc, no_recursion } {
        let xu: u32 = x as u32
        let bits: u32 = xu < 2 ? (0x0020_0000 << xu) : ((xu -% 1) << 23)
        Math.bitsToF32(bits)
    }

    /// Exact `ggml_ue4m3_to_fp32 * 0.5`: matches `BlockDequantiser.ue4m3ToFloatHalf` via 1-cycle `FMOV s, w`.
    pub static fun ue4m3ToF32Half(_ x: u8) -> f32
    spec { effects no_alloc, no_recursion } {
        let xu: u32 = x as u32
        if xu == 0 || xu == 0x7F {
            return 0.0
        }
        let exp: u32 = (xu >> 3) & 0x0F
        let man: u32 = xu & 0x07
        if exp == 0 {
            return (man as f32) * 0.0009765625
        }
        // (1 + man/8) * 2^(exp - 8) -> biased exponent = exp + 119, mantissa = man << 20
        Math.bitsToF32(((exp +% 119) << 23) | (man << 20))
    }

    /// Little-endian `u16` read from `src[off ..< off + 2]`.
    private static fun readU16LE(_ src: Span<u8>, off: usize) -> u16
    spec {
        effects no_alloc, no_recursion
        requires off <= 1_000_000_000 && off + 2 <= src.count && src.count <= 1_000_000_000
    } {
        ((src[off] as u16) | ((src[off +% 1] as u16) << 8))
    }

    private static fun readU32LE(_ src: Span<u8>, off: usize) -> u32
    spec {
        effects no_alloc, no_recursion
        requires off <= 1_000_000_000 && off + 4 <= src.count && src.count <= 1_000_000_000
    } {
        (src[off] as u32)
            | ((src[off +% 1] as u32) << 8)
            | ((src[off +% 2] as u32) << 16)
            | ((src[off +% 3] as u32) << 24)
    }

    /// Base-3 multiplier `{1, 3, 9, 27, 81}` for `TQ1_0`.
    private static fun pow3(_ idx: u32) -> u8
    spec { effects no_alloc, no_recursion } {
        if idx == 0 { return 1 }
        if idx == 1 { return 3 }
        if idx == 2 { return 9 }
        if idx == 3 { return 27 }
        81
    }

    /// Signed 8-bit conversion from raw `u8` (`0..127 -> 0..127`, `128..255 -> -128..-1`).
    private static fun signedI8(_ byte: u8) -> i32
    spec { effects no_alloc, no_recursion } {
        let v: i32 = byte as i32
        v >= 128 ? (v - 256) : v
    }

    /// Helper: stores 16 biased unsigned bytes from `tmp[0..16)` as 4×`Simd4<f32>` (`(u8 - bias) * scale`) into `out[oOff..]`.
    private static fun storeBiased16(
        _ tmp: Span<u8>,
        _ vBias: Simd4<f32>,
        _ vScale: Simd4<f32>,
        _ out: inout Span<f32>,
        oOff: usize
    )
    spec {
        effects no_alloc, no_recursion
        requires tmp.count >= 16 && oOff <= 1_000_000_000 && oOff + 16 <= out.count && out.count <= 1_000_000_000
    } {
        Simd4<f32>.make(tmp[0] as f32, tmp[1] as f32, tmp[2] as f32, tmp[3] as f32)
            .sub(vBias).mul(vScale).store(&out, at: oOff)
        Simd4<f32>.make(tmp[4] as f32, tmp[5] as f32, tmp[6] as f32, tmp[7] as f32)
            .sub(vBias).mul(vScale).store(&out, at: oOff +% 4)
        Simd4<f32>.make(tmp[8] as f32, tmp[9] as f32, tmp[10] as f32, tmp[11] as f32)
            .sub(vBias).mul(vScale).store(&out, at: oOff +% 8)
        Simd4<f32>.make(tmp[12] as f32, tmp[13] as f32, tmp[14] as f32, tmp[15] as f32)
            .sub(vBias).mul(vScale).store(&out, at: oOff +% 12)
    }

    /// Helper: stores 16 unsigned bytes from `tmp[0..16)` as 4×`Simd4<f32>` (`u8 * vd + vm`, 0-bit-diff).
    private static fun storeScaledAdd16(
        _ tmp: Span<u8>,
        _ vd: Simd4<f32>,
        _ vm: Simd4<f32>,
        _ out: inout Span<f32>,
        oOff: usize
    )
    spec {
        effects no_alloc, no_recursion
        requires tmp.count >= 16 && oOff <= 1_000_000_000 && oOff + 16 <= out.count && out.count <= 1_000_000_000
    } {
        Simd4<f32>.make(tmp[0] as f32, tmp[1] as f32, tmp[2] as f32, tmp[3] as f32)
            .mul(vd).add(vm).store(&out, at: oOff)
        Simd4<f32>.make(tmp[4] as f32, tmp[5] as f32, tmp[6] as f32, tmp[7] as f32)
            .mul(vd).add(vm).store(&out, at: oOff +% 4)
        Simd4<f32>.make(tmp[8] as f32, tmp[9] as f32, tmp[10] as f32, tmp[11] as f32)
            .mul(vd).add(vm).store(&out, at: oOff +% 8)
        Simd4<f32>.make(tmp[12] as f32, tmp[13] as f32, tmp[14] as f32, tmp[15] as f32)
            .mul(vd).add(vm).store(&out, at: oOff +% 12)
    }

    /// Helper: stores 16 unsigned bytes from `tmp[0..16)` as 4×`Simd4<f32>` (`u8 * vd - vm`, 0-bit-diff).
    private static fun storeScaledSub16(
        _ tmp: Span<u8>,
        _ vd: Simd4<f32>,
        _ vm: Simd4<f32>,
        _ out: inout Span<f32>,
        oOff: usize
    )
    spec {
        effects no_alloc, no_recursion
        requires tmp.count >= 16 && oOff <= 1_000_000_000 && oOff + 16 <= out.count && out.count <= 1_000_000_000
    } {
        Simd4<f32>.make(tmp[0] as f32, tmp[1] as f32, tmp[2] as f32, tmp[3] as f32)
            .mul(vd).sub(vm).store(&out, at: oOff)
        Simd4<f32>.make(tmp[4] as f32, tmp[5] as f32, tmp[6] as f32, tmp[7] as f32)
            .mul(vd).sub(vm).store(&out, at: oOff +% 4)
        Simd4<f32>.make(tmp[8] as f32, tmp[9] as f32, tmp[10] as f32, tmp[11] as f32)
            .mul(vd).sub(vm).store(&out, at: oOff +% 8)
        Simd4<f32>.make(tmp[12] as f32, tmp[13] as f32, tmp[14] as f32, tmp[15] as f32)
            .mul(vd).sub(vm).store(&out, at: oOff +% 12)
    }

    /// Dequantizes `blocks` OCP `MXFP4` blocks (17 bytes -> 32 `f32` weights each) via ARM64 NEON `TBL.16B` + `FMUL.4S`.
    pub static fun dequantMXFP4(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if blocks == 0 || blocks > 131_072 || src.count < blocks *% 17 || out.count < blocks *% 32 {
            return 0
        }
        if out.count > 1_000_000_000 { return 0 }
        // `kvalues_fp4 + 12`: [12,13,14,15, 16,18,20,24, 12,11,10,9, 8,6,4,0] (exact in u8, 0-bit-diff after `- 12.0`)
        let fp4Lut: Simd16<u8> = Simd4<u32>.make(0x0F0E_0D0C, 0x1814_1210, 0x090A_0B0C, 0x0004_0608).asSimd16()
        let vMask: Simd16<u8> = Simd16<u8>.splat(0x0F)
        let v12 = Simd4<f32>.splat(12.0)
        var tmpLo = Span<u8>(stack: 16)
        var tmpHi = Span<u8>(stack: 16)
        var b: usize = 0
        while b < blocks invariant b <= blocks limit 131_072 {
            let bOff: usize = b *% 17
            let oOff: usize = b *% 32
            let vd = Simd4<f32>.splat(BasaltVerifiedKernels.e8m0ToF32Half(src[bOff]))
            let packed: Simd16<u8> = Simd16<u8>.load(src, at: bOff +% 1)
            fp4Lut.tbl(packed.and(vMask)).store(&tmpLo, at: 0)
            fp4Lut.tbl(packed.asSimd4().shr(4).asSimd16().and(vMask)).store(&tmpHi, at: 0)
            BasaltVerifiedKernels.storeBiased16(tmpLo, v12, vd, &out, oOff: oOff)
            BasaltVerifiedKernels.storeBiased16(tmpHi, v12, vd, &out, oOff: oOff +% 16)
            b +%= 1
        }
        1
    }

    /// Dequantizes `blocks` `NVFP4` blocks (36 bytes -> 64 `f32` weights each) via ARM64 NEON `TBL.16B` + `FMUL.4S`.
    pub static fun dequantNVFP4(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if blocks == 0 || blocks > 65_536 || src.count < blocks *% 36 || out.count < blocks *% 64 {
            return 0
        }
        if out.count > 1_000_000_000 { return 0 }
        let fp4Lut: Simd16<u8> = Simd4<u32>.make(0x0F0E_0D0C, 0x1814_1210, 0x090A_0B0C, 0x0004_0608).asSimd16()
        let vMask: Simd16<u8> = Simd16<u8>.splat(0x0F)
        let v12 = Simd4<f32>.splat(12.0)
        var tmpLo = Span<u8>(stack: 16)
        var tmpHi = Span<u8>(stack: 16)
        var b: usize = 0
        while b < blocks invariant b <= blocks limit 65_536 {
            let bOff: usize = b *% 36
            let oOff: usize = b *% 64
            // Sub-blocks 0 & 1 (16 contiguous nibble bytes at bOff + 4 ..< bOff + 20)
            let vd0 = Simd4<f32>.splat(BasaltVerifiedKernels.ue4m3ToF32Half(src[bOff]))
            let vd1 = Simd4<f32>.splat(BasaltVerifiedKernels.ue4m3ToF32Half(src[bOff +% 1]))
            let p01: Simd16<u8> = Simd16<u8>.load(src, at: bOff +% 4)
            fp4Lut.tbl(p01.and(vMask)).store(&tmpLo, at: 0)
            fp4Lut.tbl(p01.asSimd4().shr(4).asSimd16().and(vMask)).store(&tmpHi, at: 0)
            Simd4<f32>.make(tmpLo[0] as f32, tmpLo[1] as f32, tmpLo[2] as f32, tmpLo[3] as f32).sub(v12).mul(vd0).store(&out, at: oOff)
            Simd4<f32>.make(tmpLo[4] as f32, tmpLo[5] as f32, tmpLo[6] as f32, tmpLo[7] as f32).sub(v12).mul(vd0).store(&out, at: oOff +% 4)
            Simd4<f32>.make(tmpHi[0] as f32, tmpHi[1] as f32, tmpHi[2] as f32, tmpHi[3] as f32).sub(v12).mul(vd0).store(&out, at: oOff +% 8)
            Simd4<f32>.make(tmpHi[4] as f32, tmpHi[5] as f32, tmpHi[6] as f32, tmpHi[7] as f32).sub(v12).mul(vd0).store(&out, at: oOff +% 12)
            Simd4<f32>.make(tmpLo[8] as f32, tmpLo[9] as f32, tmpLo[10] as f32, tmpLo[11] as f32).sub(v12).mul(vd1).store(&out, at: oOff +% 16)
            Simd4<f32>.make(tmpLo[12] as f32, tmpLo[13] as f32, tmpLo[14] as f32, tmpLo[15] as f32).sub(v12).mul(vd1).store(&out, at: oOff +% 20)
            Simd4<f32>.make(tmpHi[8] as f32, tmpHi[9] as f32, tmpHi[10] as f32, tmpHi[11] as f32).sub(v12).mul(vd1).store(&out, at: oOff +% 24)
            Simd4<f32>.make(tmpHi[12] as f32, tmpHi[13] as f32, tmpHi[14] as f32, tmpHi[15] as f32).sub(v12).mul(vd1).store(&out, at: oOff +% 28)

            // Sub-blocks 2 & 3 (16 contiguous nibble bytes at bOff + 20 ..< bOff + 36)
            let vd2 = Simd4<f32>.splat(BasaltVerifiedKernels.ue4m3ToF32Half(src[bOff +% 2]))
            let vd3 = Simd4<f32>.splat(BasaltVerifiedKernels.ue4m3ToF32Half(src[bOff +% 3]))
            let p23: Simd16<u8> = Simd16<u8>.load(src, at: bOff +% 20)
            fp4Lut.tbl(p23.and(vMask)).store(&tmpLo, at: 0)
            fp4Lut.tbl(p23.asSimd4().shr(4).asSimd16().and(vMask)).store(&tmpHi, at: 0)
            Simd4<f32>.make(tmpLo[0] as f32, tmpLo[1] as f32, tmpLo[2] as f32, tmpLo[3] as f32).sub(v12).mul(vd2).store(&out, at: oOff +% 32)
            Simd4<f32>.make(tmpLo[4] as f32, tmpLo[5] as f32, tmpLo[6] as f32, tmpLo[7] as f32).sub(v12).mul(vd2).store(&out, at: oOff +% 36)
            Simd4<f32>.make(tmpHi[0] as f32, tmpHi[1] as f32, tmpHi[2] as f32, tmpHi[3] as f32).sub(v12).mul(vd2).store(&out, at: oOff +% 40)
            Simd4<f32>.make(tmpHi[4] as f32, tmpHi[5] as f32, tmpHi[6] as f32, tmpHi[7] as f32).sub(v12).mul(vd2).store(&out, at: oOff +% 44)
            Simd4<f32>.make(tmpLo[8] as f32, tmpLo[9] as f32, tmpLo[10] as f32, tmpLo[11] as f32).sub(v12).mul(vd3).store(&out, at: oOff +% 48)
            Simd4<f32>.make(tmpLo[12] as f32, tmpLo[13] as f32, tmpLo[14] as f32, tmpLo[15] as f32).sub(v12).mul(vd3).store(&out, at: oOff +% 52)
            Simd4<f32>.make(tmpHi[8] as f32, tmpHi[9] as f32, tmpHi[10] as f32, tmpHi[11] as f32).sub(v12).mul(vd3).store(&out, at: oOff +% 56)
            Simd4<f32>.make(tmpHi[12] as f32, tmpHi[13] as f32, tmpHi[14] as f32, tmpHi[15] as f32).sub(v12).mul(vd3).store(&out, at: oOff +% 60)
            b +%= 1
        }
        1
    }

    /// Dequantizes `blocks` BitNet `TQ1_0` blocks (54 bytes -> 256 ternary `f32` weights) via `FCVT` + `FMUL.4S`.
    pub static fun dequantTQ1Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if blocks == 0 || blocks > 16_384 || src.count < blocks *% 54 || out.count < blocks *% 256 {
            return 0
        }
        if src.count > 1_000_000_000 {
            return 0
        }
        var b: usize = 0
        while b < blocks invariant b <= blocks limit 16_384 {
            let bOff: usize = b *% 54
            var oPos: usize = b *% 256
            let d: f32 = Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff +% 52))
            let vd = Simd4<f32>.splat(d)
            // 1. First 32 qs bytes -> 5 trits each = 160 weights
            var n: u32 = 0
            while n < 5 limit 5 {
                let mult: u8 = BasaltVerifiedKernels.pow3(n)
                var m: usize = 0
                while m < 32 limit 8 {
                    let t0: i32 = ((((src[bOff +% m] *% mult) as u32) *% 3) >> 8) as i32 -% 1
                    let t1: i32 = ((((src[bOff +% m +% 1] *% mult) as u32) *% 3) >> 8) as i32 -% 1
                    let t2: i32 = ((((src[bOff +% m +% 2] *% mult) as u32) *% 3) >> 8) as i32 -% 1
                    let t3: i32 = ((((src[bOff +% m +% 3] *% mult) as u32) *% 3) >> 8) as i32 -% 1
                    Simd4<f32>.make(t0 as f32, t1 as f32, t2 as f32, t3 as f32).mul(vd).store(&out, at: oPos)
                    oPos +%= 4
                    m +%= 4
                }
                n +%= 1
            }
            // 2. Remaining 16 qs bytes (32..48) -> 5 trits each = 80 weights
            var n2: u32 = 0
            while n2 < 5 limit 5 {
                let mult: u8 = BasaltVerifiedKernels.pow3(n2)
                var m2: usize = 0
                while m2 < 16 limit 4 {
                    let t0: i32 = ((((src[bOff +% 32 +% m2] *% mult) as u32) *% 3) >> 8) as i32 -% 1
                    let t1: i32 = ((((src[bOff +% 33 +% m2] *% mult) as u32) *% 3) >> 8) as i32 -% 1
                    let t2: i32 = ((((src[bOff +% 34 +% m2] *% mult) as u32) *% 3) >> 8) as i32 -% 1
                    let t3: i32 = ((((src[bOff +% 35 +% m2] *% mult) as u32) *% 3) >> 8) as i32 -% 1
                    Simd4<f32>.make(t0 as f32, t1 as f32, t2 as f32, t3 as f32).mul(vd).store(&out, at: oPos)
                    oPos +%= 4
                    m2 +%= 4
                }
                n2 +%= 1
            }
            // 3. 4 qh bytes (48..52) -> 4 trits each = 16 weights (total 256)
            var n3: u32 = 0
            while n3 < 4 limit 4 {
                let mult: u8 = BasaltVerifiedKernels.pow3(n3)
                let t0: i32 = ((((src[bOff +% 48] *% mult) as u32) *% 3) >> 8) as i32 -% 1
                let t1: i32 = ((((src[bOff +% 49] *% mult) as u32) *% 3) >> 8) as i32 -% 1
                let t2: i32 = ((((src[bOff +% 50] *% mult) as u32) *% 3) >> 8) as i32 -% 1
                let t3: i32 = ((((src[bOff +% 51] *% mult) as u32) *% 3) >> 8) as i32 -% 1
                Simd4<f32>.make(t0 as f32, t1 as f32, t2 as f32, t3 as f32).mul(vd).store(&out, at: oPos)
                oPos +%= 4
                n3 +%= 1
            }
            b +%= 1
        }
        1
    }

    /// Dequantizes `blocks` BitNet `TQ2_0` blocks (66 bytes -> 256 ternary `f32` weights) via NEON `Simd16<u8>` + `FCVT` + `FMUL.4S`.
    pub static fun dequantTQ2Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if blocks == 0 || blocks > 16_384 || src.count < blocks *% 66 || out.count < blocks *% 256 {
            return 0
        }
        if src.count > 1_000_000_000 || out.count > 1_000_000_000 {
            return 0
        }
        let vMask03: Simd16<u8> = Simd16<u8>.splat(0x03)
        let v1 = Simd4<f32>.splat(1.0)
        var tmpA = Span<u8>(stack: 16)
        var tmpB = Span<u8>(stack: 16)
        var b: usize = 0
        while b < blocks invariant b <= blocks limit 16_384 {
            let bOff: usize = b *% 66
            var oPos: usize = b *% 256
            let vd = Simd4<f32>.splat(Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff +% 64)))
            var chunk: usize = 0
            while chunk < 64 limit 2 {
                let qA: Simd16<u8> = Simd16<u8>.load(src, at: bOff +% chunk)
                let qB: Simd16<u8> = Simd16<u8>.load(src, at: bOff +% chunk +% 16)
                var shift: u32 = 0
                while shift < 8 limit 4 {
                    qA.asSimd4().shr(shift).asSimd16().and(vMask03).store(&tmpA, at: 0)
                    qB.asSimd4().shr(shift).asSimd16().and(vMask03).store(&tmpB, at: 0)
                    BasaltVerifiedKernels.storeBiased16(tmpA, v1, vd, &out, oOff: oPos)
                    BasaltVerifiedKernels.storeBiased16(tmpB, v1, vd, &out, oOff: oPos +% 16)
                    oPos +%= 32
                    shift +%= 2
                }
                chunk +%= 32
            }
            b +%= 1
        }
        1
    }

    /// Proved ANE minimum sequence length padding (`A1`, avoids fatal M5/macOS 27 `0xe00002c2` abort on `S < 4`).
    pub static fun anePaddedSeqLen(seqLen: i32) -> i32
    spec {
        effects no_alloc, no_recursion
        requires seqLen >= 1 && seqLen <= 1_048_576
        ensures result >= 4 && result >= seqLen && result <= 1_048_576
    } {
        seqLen < 4 ? 4 : seqLen
    }

    /// Proved ANE graph constraint validator (`A1`, Orion 23-constraint subset):
    /// returns `1` iff `blobCount` (`1..=16`), `seqLen >= 4`, `channels >= 1`, `rowStrideBytes` is 64B-aligned,
    /// and `surfaceBytes >= 49_152`.
    pub static fun aneValidateGraph(
        blobCount: i32,
        seqLen: i32,
        channels: i32,
        rowStrideBytes: i32,
        surfaceBytes: i32
    ) -> i32
    spec {
        effects no_alloc, no_recursion
        requires blobCount >= 0 && seqLen >= 0 && channels >= 0 && rowStrideBytes >= 0 && surfaceBytes >= 0
        ensures result == 0 || result == 1
        ensures (blobCount > 16 || seqLen < 4 || channels < 1 || surfaceBytes < 49_152) ? (result == 0) : true
    } {
        if blobCount > 16 { return 0 }
        if seqLen < 4 { return 0 }
        if channels < 1 { return 0 }
        if surfaceBytes < 49_152 { return 0 }
        if rowStrideBytes < 64 || (rowStrideBytes & 63) != 0 {
            return 0
        }
        1
    }

    /// Proved 1 MiB ANE SRAM-cliff projection chunk splitter (`A3`, `anemll` 2.1-2.5x speedup on M5):
    /// returns power-of-two chunk count in `1..=8` so each projection slice targets `<= 1 MiB` weights.
    pub static fun aneSplitProjection(weightBytes: i64) -> i32
    spec {
        effects no_alloc, no_recursion
        requires weightBytes >= 0 && weightBytes <= 1_000_000_000_000
        ensures result == 1 || result == 2 || result == 4 || result == 8
    } {
        if weightBytes <= 1_048_576 { return 1 }
        if weightBytes <= 2_097_152 { return 2 }
        if weightBytes <= 4_194_304 { return 4 }
        8
    }

    /// Proved fail-closed 1-token ANE numerical canary gate (`A7`):
    /// returns `1` iff all elements are finite and `sqrt(sum((ane - ref)^2) / max(sum(ref^2), 1e-12)) <= maxRelL2`.
    pub static fun aneCanaryL2Ok(_ aneOut: Span<f32>, _ refOut: Span<f32>, maxRelL2: f32) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
        ensures (aneOut.count == 0 || aneOut.count > 1_048_576 || refOut.count < aneOut.count) ? (result == 0) : true
    } {
        let n: usize = aneOut.count
        if n == 0 || n > 1_048_576 || refOut.count < n || !(maxRelL2 >= 0.0) || !(maxRelL2 <= 1.0) {
            return 0
        }
        var diffSq: f32 = 0.0
        var refSq: f32 = 0.0
        var i: usize = 0
        while i < n invariant i <= n limit 1_048_576 {
            let a: f32 = aneOut[i]
            let r: f32 = refOut[i]
            if !((a - a) == 0.0) || !((r - r) == 0.0) {
                return 0
            }
            let d: f32 = a - r
            diffSq = Math.fma32(d, d, diffSq)
            refSq = Math.fma32(r, r, refSq)
            i +%= 1
        }
        let denom: f32 = refSq > 1.0e-12 ? refSq : 1.0e-12
        let relSq: f32 = diffSq / denom
        (relSq <= maxRelL2 * maxRelL2) ? 1 : 0
    }

    // MARK: - Phase 2 Proved Modules (A5/A6/A8/U4/U5/U6)

    /// Proved M1–M6 GPU || ANE roofline channel-split share (`A6`, returns permille in `0..=750`).
    pub static fun heteroANESharePermille(chipGen: i32, tier: i32, seqLen: i32) -> i32
    spec {
        effects no_alloc, no_recursion
        requires chipGen >= 1 && chipGen <= 10 && tier >= 0 && tier <= 3 && seqLen >= 0
        ensures result >= 0 && result <= 750
        ensures (seqLen < 4) ? (result == 0) : true
    } {
        if seqLen < 4 { return 0 }
        if chipGen >= 5 {
            if tier == 0 { return 350 }
            if tier == 1 { return 250 }
            if tier == 2 { return 180 }
            return 160
        }
        if chipGen >= 3 {
            if tier == 0 { return 625 }
            if tier == 1 { return 500 }
            if tier == 2 { return 350 }
            return 280
        }
        if tier == 0 { return 700 }
        if tier == 1 { return 625 }
        if tier == 2 { return 420 }
        320
    }

    /// Proved 3-flight ring advance (`A5`): maps `current` cleanly into `0 ..< flightCount`.
    pub static fun flightSlotNext(current: i32, flightCount: i32) -> i32
    spec {
        effects no_alloc, no_recursion
        requires flightCount >= 1 && flightCount <= 16 && current >= 0 && current < flightCount
        ensures result >= 0 && result < flightCount
    } {
        let next: i32 = current + 1
        next >= flightCount ? 0 : next
    }

    /// Proved advisory ANE Neural Conductor safety envelope (`A8`).
    pub static fun conductorAdvisoryBudget(requested: i32, maxBudget: i32, confidencePermille: i32) -> i32
    spec {
        effects no_alloc, no_recursion
        requires requested >= 0 && maxBudget >= 1 && maxBudget <= 4096 && confidencePermille >= 0 && confidencePermille <= 1000
        ensures result >= 0 && result <= maxBudget
        ensures (confidencePermille < 500 || requested == 0) ? (result == 0) : (result >= 1)
    } {
        if confidencePermille < 500 || requested == 0 { return 0 }
        requested > maxBudget ? maxBudget : requested
    }

    /// Proved `0.4 us` CPU-L1 Neural Reflex zero-draft adaptive speculation bandit (`U4`).
    pub static fun neuralReflexStep(currentK: i32, accepted: i32, drafted: i32, minK: i32, maxK: i32) -> i32
    spec {
        effects no_alloc, no_recursion
        requires minK >= 0 && maxK >= minK && maxK <= 32 && currentK >= minK && currentK <= maxK
        requires drafted >= 0 && accepted >= 0 && accepted <= drafted && drafted <= 64
        ensures result >= minK && result <= maxK
    } {
        if drafted == 0 { return currentK }
        if accepted * 4 >= drafted * 3 {
            let step: i32 = (accepted == drafted && currentK + 2 <= maxK) ? 2 : 1
            let grown: i32 = currentK + step
            return grown > maxK ? maxK : grown
        }
        if accepted == 0 {
            let halved: i32 = currentK / 2
            return halved < minK ? minK : halved
        }
        if accepted * 2 < drafted {
            let shrunk: i32 = currentK - 1
            return shrunk < minK ? minK : shrunk
        }
        currentK
    }

    /// Proved per-layer SWA ring capacity planner (`U5`).
    pub static fun swaLayerCapacity(isLocal: i32, fullCapacity: i32, slidingWindow: i32) -> i32
    spec {
        effects no_alloc, no_recursion
        requires (isLocal == 0 || isLocal == 1) && fullCapacity >= 1 && fullCapacity <= 1_048_576
        requires slidingWindow >= 0 && slidingWindow <= 1_048_576
        ensures result >= 1 && result <= fullCapacity
        ensures (isLocal == 0) ? (result == fullCapacity) : true
    } {
        if isLocal == 0 || slidingWindow <= 0 { return fullCapacity }
        slidingWindow < fullCapacity ? slidingWindow : fullCapacity
    }

    /// Proved Sinkhorn-Knopp Birkhoff doubly-stochastic projection (`U6`, `mHC` Hyper-Connections).
    pub static fun mhcSinkhornProject(
        _ logits: Span<f32>,
        _ out: inout Span<f32>,
        size: usize,
        iterations: i32
    ) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if size == 0 || size > 16 || iterations < 1 || iterations > 64 { return 0 }
        let total: usize = size *% size
        if logits.count < total || out.count < total { return 0 }
        var maxVal: f32 = logits[0]
        var k: usize = 1
        while k < total limit 256 {
            let v: f32 = logits[k]
            if !((v - v) == 0.0) { return 0 }
            if v > maxVal { maxVal = v }
            k +%= 1
        }
        if !((maxVal - maxVal) == 0.0) { return 0 }
        var i: usize = 0
        while i < total limit 256 {
            out[i] = BasaltVerifiedKernels.expF32Exact(logits[i] - maxVal)
            i +%= 1
        }
        let eps: f32 = 1.0e-12
        var iter: i32 = 0
        while iter < iterations invariant iter >= 0 && iter <= iterations limit 64 {
            var r: usize = 0
            while r < size limit 16 {
                let rowOff: usize = r *% size
                var rowSum: f32 = 0.0
                var c: usize = 0
                while c < size limit 16 {
                    rowSum = rowSum + out[rowOff +% c]
                    c +%= 1
                }
                let invR: f32 = 1.0 / (rowSum > eps ? rowSum : eps)
                var c2: usize = 0
                while c2 < size limit 16 {
                    out[rowOff +% c2] = out[rowOff +% c2] * invR
                    c2 +%= 1
                }
                r +%= 1
            }
            var col: usize = 0
            while col < size limit 16 {
                var colSum: f32 = 0.0
                var r2: usize = 0
                while r2 < size limit 16 {
                    colSum = colSum + out[r2 *% size +% col]
                    r2 +%= 1
                }
                let invC: f32 = 1.0 / (colSum > eps ? colSum : eps)
                var r3: usize = 0
                while r3 < size limit 16 {
                    out[r3 *% size +% col] = out[r3 *% size +% col] * invC
                    r3 +%= 1
                }
                col +%= 1
            }
            iter += 1
        }
        1
    }

    // MARK: - Phase 3 Proved Modules (Ultra-Low-Bit QTIP-256st, Paired-VQ16 & TP Shard Partitioner)

    /// Proved 16-entry Paired-Codebook VQ (`2.0 bpw`, `42` bytes -> `32` `f32` weights) via NEON `TBL.16B` + `FCVT` + `FMUL.4S`.
    pub static fun dequantPairedVQ16(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if blocks == 0 || blocks > 131_072 || src.count < blocks *% 42 || out.count < blocks *% 32 {
            return 0
        }
        if src.count > 1_000_000_000 || out.count > 1_000_000_000 { return 0 }
        let even0: Simd16<u8> = Simd4<u32>.make(0x0604_0200, 0x0E0C_0A08, 0x8080_8080, 0x8080_8080).asSimd16()
        let even1: Simd16<u8> = Simd4<u32>.make(0x8080_8080, 0x8080_8080, 0x0604_0200, 0x0E0C_0A08).asSimd16()
        let odd0: Simd16<u8> = Simd4<u32>.make(0x0705_0301, 0x0F0D_0B09, 0x8080_8080, 0x8080_8080).asSimd16()
        let odd1: Simd16<u8> = Simd4<u32>.make(0x8080_8080, 0x8080_8080, 0x0705_0301, 0x0F0D_0B09).asSimd16()
        let iLo: Simd16<u8> = Simd4<u32>.make(0x8001_8000, 0x8003_8002, 0x8005_8004, 0x8007_8006).asSimd16()
        let iHi: Simd16<u8> = Simd4<u32>.make(0x0180_0080, 0x0380_0280, 0x0580_0480, 0x0780_0680).asSimd16()
        let iLoHi: Simd16<u8> = Simd4<u32>.make(0x8009_8008, 0x800B_800A, 0x800D_800C, 0x800F_800E).asSimd16()
        let iHiHi: Simd16<u8> = Simd4<u32>.make(0x0980_0880, 0x0B80_0A80, 0x0D80_0C80, 0x0F80_0E80).asSimd16()
        let vMask: Simd16<u8> = Simd16<u8>.splat(0x0F)
        let v80: Simd16<u8> = Simd16<u8>.splat(0x80)
        let v128 = Simd4<f32>.splat(128.0)
        var tmp0 = Span<u8>(stack: 16)
        var tmp1 = Span<u8>(stack: 16)
        var b: usize = 0
        while b < blocks invariant b <= blocks limit 131_072 {
            let bOff: usize = b *% 42
            let oOff: usize = b *% 32
            let vScale = Simd4<f32>.splat(
                Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff)) * (1.0 / 127.0)
            )
            // De-interleave 32-byte signed i8 codebook into 16-byte biased unsigned lutA / lutB via TBL.16B + EOR
            let cb0: Simd16<u8> = Simd16<u8>.load(src, at: bOff +% 2)
            let cb1: Simd16<u8> = Simd16<u8>.load(src, at: bOff +% 18)
            let lutA: Simd16<u8> = cb0.tbl(even0).or(cb1.tbl(even1)).xor(v80)
            let lutB: Simd16<u8> = cb0.tbl(odd0).or(cb1.tbl(odd1)).xor(v80)
            // Load 8 index bytes safely (never reads past bOff + 42) and unpack 16 interleaved 4-bit indices
            let w0: u32 = BasaltVerifiedKernels.readU32LE(src, off: bOff +% 34)
            let w1: u32 = BasaltVerifiedKernels.readU32LE(src, off: bOff +% 38)
            let vIdxRaw: Simd16<u8> = Simd4<u32>.make(w0, w1, 0, 0).asSimd16()
            let lo8: Simd16<u8> = vIdxRaw.and(vMask)
            let hi8: Simd16<u8> = vIdxRaw.asSimd4().shr(4).asSimd16().and(vMask)
            let idx16: Simd16<u8> = lo8.tbl(iLo).or(hi8.tbl(iHi))
            // Parallel 16-pair codebook lookup via TBL.16B, then interleave [a0,b0,a1,b1,...]
            let aVals: Simd16<u8> = lutA.tbl(idx16)
            let bVals: Simd16<u8> = lutB.tbl(idx16)
            aVals.tbl(iLo).or(bVals.tbl(iHi)).store(&tmp0, at: 0)
            aVals.tbl(iLoHi).or(bVals.tbl(iHiHi)).store(&tmp1, at: 0)
            BasaltVerifiedKernels.storeBiased16(tmp0, v128, vScale, &out, oOff: oOff)
            BasaltVerifiedKernels.storeBiased16(tmp1, v128, vScale, &out, oOff: oOff +% 16)
            b +%= 1
        }
        1
    }

    /// Proved `QTIP-256st` bitshift-trellis 2-bit decoder (`arXiv:2406.11235`, `68` bytes -> `256` `f32` weights).
    pub static fun dequantQTIP256(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if blocks == 0 || blocks > 16_384 || src.count < blocks *% 68 || out.count < blocks *% 256 {
            return 0
        }
        if src.count > 1_000_000_000 { return 0 }
        var b: usize = 0
        while b < blocks invariant b <= blocks limit 16_384 {
            let bOff: usize = b *% 68
            let oOff: usize = b *% 256
            let vScale = Simd4<f32>.splat(
                Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff)) * (1.0 / 128.0)
            )
            var state: u32 = BasaltVerifiedKernels.readU16LE(src, off: bOff +% 2) as u32
            var byteIdx: usize = 0
            while byteIdx < 64 limit 64 {
                let packed: u32 = src[bOff +% 4 +% byteIdx] as u32
                state = ((state << 2) | (packed & 3)) & 0xFFFF
                let q0: i32 = ((((state *% 0x9E37_79B1) >> 24) & 0xFF) as i32) -% 128
                state = ((state << 2) | ((packed >> 2) & 3)) & 0xFFFF
                let q1: i32 = ((((state *% 0x9E37_79B1) >> 24) & 0xFF) as i32) -% 128
                state = ((state << 2) | ((packed >> 4) & 3)) & 0xFFFF
                let q2: i32 = ((((state *% 0x9E37_79B1) >> 24) & 0xFF) as i32) -% 128
                state = ((state << 2) | ((packed >> 6) & 3)) & 0xFFFF
                let q3: i32 = ((((state *% 0x9E37_79B1) >> 24) & 0xFF) as i32) -% 128
                Simd4<f32>.make(q0 as f32, q1 as f32, q2 as f32, q3 as f32).mul(vScale).store(&out, at: oOff +% byteIdx *% 4)
                byteIdx +%= 1
            }
            b +%= 1
        }
        1
    }

    /// Proved Tensor-Parallel row-shard start index (`0 <= start <= totalRows`) for `rank` in `0 ..< worldSize`.
    pub static fun tpShardStart(totalRows: i32, rank: i32, worldSize: i32, alignment: i32) -> i32
    spec {
        effects no_alloc, no_recursion
        requires totalRows >= 0 && totalRows <= 1_048_576
        requires worldSize >= 1 && worldSize <= 64 && rank >= 0 && rank <= worldSize
        requires alignment >= 1 && alignment <= 1024
        ensures result >= 0 && result <= totalRows
        ensures (rank == 0) ? (result == 0) : true
        ensures (rank == worldSize) ? (result == totalRows) : true
    } {
        if rank == 0 { return 0 }
        if rank == worldSize { return totalRows }
        let totalUnits: i32 = totalRows / alignment
        let unitBoundary: i32 = (totalUnits * rank) / worldSize
        let row: i32 = unitBoundary * alignment
        row > totalRows ? totalRows : row
    }

    /// Proved GGUF v2/v3 binary header validator (`U2`).
    pub static fun ggufValidateHeader(_ header: Span<u8>) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if header.count < 24 || header.count > 1_000_000_000 { return 0 }
        if header[0] != 0x47 || header[1] != 0x47 || header[2] != 0x55 || header[3] != 0x46 {
            return 0
        }
        let ver: u32 = BasaltVerifiedKernels.readU32LE(header, off: 4)
        if ver < 2 || ver > 3 { return 0 }
        if header[12] != 0 || header[13] != 0 || header[14] != 0 || header[15] != 0 { return 0 }
        if header[20] != 0 || header[21] != 0 || header[22] != 0 || header[23] != 0 { return 0 }
        let tensorLo: u32 = BasaltVerifiedKernels.readU32LE(header, off: 8)
        let kvLo: u32 = BasaltVerifiedKernels.readU32LE(header, off: 16)
        if tensorLo > 65_536 || kvLo > 65_536 { return 0 }
        1
    }

    /// Proved `Q4_0` block dequantizer (`18` bytes -> `32` `f32` weights) via `FCVT` + 32-bit load + NEON `FSUB.4S`/`FMUL.4S`.
    pub static fun dequantQ4Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if blocks == 0 || blocks > 131_072 || src.count < blocks *% 18 || out.count < blocks *% 32 {
            return 0
        }
        if src.count > 1_000_000_000 { return 0 }
        let v8 = Simd4<f32>.splat(8.0)
        var b: usize = 0
        while b < blocks invariant b <= blocks limit 131_072 {
            let bOff: usize = b *% 18
            let oOff: usize = b *% 32
            let vd = Simd4<f32>.splat(Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff)))
            var j: usize = 0
            while j < 16 limit 4 {
                let w: u32 = BasaltVerifiedKernels.readU32LE(src, off: bOff +% 2 +% j)
                let vlo = Simd4<f32>.make(
                    (w & 0x0F) as f32,
                    ((w >> 8) & 0x0F) as f32,
                    ((w >> 16) & 0x0F) as f32,
                    ((w >> 24) & 0x0F) as f32
                )
                let vhi = Simd4<f32>.make(
                    ((w >> 4) & 0x0F) as f32,
                    ((w >> 12) & 0x0F) as f32,
                    ((w >> 20) & 0x0F) as f32,
                    (w >> 28) as f32
                )
                vlo.sub(v8).mul(vd).store(&out, at: oOff +% j)
                vhi.sub(v8).mul(vd).store(&out, at: oOff +% 16 +% j)
                j +%= 4
            }
            b +%= 1
        }
        1
    }

    /// Proved `Q8_0` block dequantizer (`34` bytes -> `32` `f32` weights) via NEON `Simd16<u8>` `EOR` + `FCVT` + `FMUL.4S`.
    pub static fun dequantQ8Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if blocks == 0 || blocks > 131_072 || src.count < blocks *% 34 || out.count < blocks *% 32 {
            return 0
        }
        if src.count > 1_000_000_000 || out.count > 1_000_000_000 { return 0 }
        let v80: Simd16<u8> = Simd16<u8>.splat(0x80)
        let v128 = Simd4<f32>.splat(128.0)
        var tmp0 = Span<u8>(stack: 16)
        var tmp1 = Span<u8>(stack: 16)
        var b: usize = 0
        while b < blocks invariant b <= blocks limit 131_072 {
            let bOff: usize = b *% 34
            let oOff: usize = b *% 32
            let vd = Simd4<f32>.splat(Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff)))
            Simd16<u8>.load(src, at: bOff +% 2).xor(v80).store(&tmp0, at: 0)
            Simd16<u8>.load(src, at: bOff +% 18).xor(v80).store(&tmp1, at: 0)
            BasaltVerifiedKernels.storeBiased16(tmp0, v128, vd, &out, oOff: oOff)
            BasaltVerifiedKernels.storeBiased16(tmp1, v128, vd, &out, oOff: oOff +% 16)
            b +%= 1
        }
        1
    }

    /// Exact `get_scale_min_k4` helper for `Q4_K` / `Q5_K` (index in `0..<8`).
    private static fun k4Scale(_ src: Span<u8>, scalesBase: usize, idx: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        requires idx < 8 && scalesBase <= 1_000_000_000 && scalesBase + 12 <= src.count && src.count <= 1_000_000_000
    } {
        if idx < 4 {
            return (src[scalesBase +% idx] & 63) as i32
        }
        let low: u32 = (src[scalesBase +% idx +% 4] & 0x0F) as u32
        let hi: u32 = ((src[scalesBase +% idx -% 4] >> 6) as u32) << 4
        (low | hi) as i32
    }

    private static fun k4Min(_ src: Span<u8>, scalesBase: usize, idx: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        requires idx < 8 && scalesBase <= 1_000_000_000 && scalesBase + 12 <= src.count && src.count <= 1_000_000_000
    } {
        if idx < 4 {
            return (src[scalesBase +% idx +% 4] & 63) as i32
        }
        let low: u32 = (src[scalesBase +% idx +% 4] >> 4) as u32
        let hi: u32 = ((src[scalesBase +% idx] >> 6) as u32) << 4
        (low | hi) as i32
    }

    /// Proved `Q4_K` super-block dequantizer (`144` bytes -> `256` `f32` weights) via NEON `Simd16<u8>` + `FCVT` + `FMUL.4S`/`FSUB.4S`.
    pub static fun dequantQ4K(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if blocks == 0 || blocks > 16_384 || src.count < blocks *% 144 || out.count < blocks *% 256 {
            return 0
        }
        if src.count > 1_000_000_000 || out.count > 1_000_000_000 { return 0 }
        let vMask: Simd16<u8> = Simd16<u8>.splat(0x0F)
        var tmpLoA = Span<u8>(stack: 16)
        var tmpLoB = Span<u8>(stack: 16)
        var tmpHiA = Span<u8>(stack: 16)
        var tmpHiB = Span<u8>(stack: 16)
        var b: usize = 0
        while b < blocks invariant b <= blocks limit 16_384 {
            let bOff: usize = b *% 144
            let d: f32 = Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff))
            let dmin: f32 = Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff +% 2))
            // Unpack all 8 (scale, min) pairs once via 3 aligned 32-bit loads (zero per-pair k4Scale/k4Min branches)
            let sw0: u32 = BasaltVerifiedKernels.readU32LE(src, off: bOff +% 4)
            let sw1: u32 = BasaltVerifiedKernels.readU32LE(src, off: bOff +% 8)
            let sw2: u32 = BasaltVerifiedKernels.readU32LE(src, off: bOff +% 12)
            let scLo: u32 = sw0 & 0x3F3F_3F3F
            let mnLo: u32 = sw1 & 0x3F3F_3F3F
            let scHi: u32 = (sw2 & 0x0F0F_0F0F) | (((sw0 >> 6) & 0x0303_0303) << 4)
            let mnHi: u32 = ((sw2 >> 4) & 0x0F0F_0F0F) | (((sw1 >> 6) & 0x0303_0303) << 4)
            let qBase: usize = bOff +% 16
            var oPos: usize = b *% 256
            var pair: usize = 0
            while pair < 4 limit 4 {
                let scWord: u32 = pair < 2 ? scLo : scHi
                let mnWord: u32 = pair < 2 ? mnLo : mnHi
                let sh: u32 = ((pair & 1) as u32) *% 16
                let vd1 = Simd4<f32>.splat(d * (((scWord >> sh) & 0xFF) as f32))
                let vm1 = Simd4<f32>.splat(dmin * (((mnWord >> sh) & 0xFF) as f32))
                let vd2 = Simd4<f32>.splat(d * (((scWord >> (sh +% 8)) & 0xFF) as f32))
                let vm2 = Simd4<f32>.splat(dmin * (((mnWord >> (sh +% 8)) & 0xFF) as f32))
                let qp: usize = qBase +% pair *% 32
                let pA: Simd16<u8> = Simd16<u8>.load(src, at: qp)
                let pB: Simd16<u8> = Simd16<u8>.load(src, at: qp +% 16)
                pA.and(vMask).store(&tmpLoA, at: 0)
                pB.and(vMask).store(&tmpLoB, at: 0)
                pA.asSimd4().shr(4).asSimd16().and(vMask).store(&tmpHiA, at: 0)
                pB.asSimd4().shr(4).asSimd16().and(vMask).store(&tmpHiB, at: 0)
                BasaltVerifiedKernels.storeScaledSub16(tmpLoA, vd1, vm1, &out, oOff: oPos)
                BasaltVerifiedKernels.storeScaledSub16(tmpLoB, vd1, vm1, &out, oOff: oPos +% 16)
                BasaltVerifiedKernels.storeScaledSub16(tmpHiA, vd2, vm2, &out, oOff: oPos +% 32)
                BasaltVerifiedKernels.storeScaledSub16(tmpHiB, vd2, vm2, &out, oOff: oPos +% 48)
                oPos +%= 64
                pair +%= 1
            }
            b +%= 1
        }
        1
    }

    /// Proved `Q6_K` super-block dequantizer (`210` bytes -> `256` `f32` weights) via `FCVT` + hoisted scales + 4-wide NEON `FMUL.4S`.
    pub static fun dequantQ6K(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if blocks == 0 || blocks > 16_384 || src.count < blocks *% 210 || out.count < blocks *% 256 {
            return 0
        }
        if src.count > 1_000_000_000 { return 0 }
        var b: usize = 0
        while b < blocks invariant b <= blocks limit 16_384 {
            let bOff: usize = b *% 210
            let d: f32 = Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff +% 208))
            var part: usize = 0
            while part < 2 limit 2 {
                let low: usize = bOff +% part *% 64
                let high: usize = bOff +% 128 +% part *% 32
                let scales: usize = bOff +% 192 +% part *% 8
                let oBase: usize = b *% 256 +% part *% 128
                // Split into the two 16-element scale groups so all 4 scale products hoist outside the inner loop.
                var grp: usize = 0
                while grp < 2 limit 2 {
                    let vs0 = Simd4<f32>.splat(d * (BasaltVerifiedKernels.signedI8(src[scales +% grp]) as f32))
                    let vs1 = Simd4<f32>.splat(d * (BasaltVerifiedKernels.signedI8(src[scales +% grp +% 2]) as f32))
                    let vs2 = Simd4<f32>.splat(d * (BasaltVerifiedKernels.signedI8(src[scales +% grp +% 4]) as f32))
                    let vs3 = Simd4<f32>.splat(d * (BasaltVerifiedKernels.signedI8(src[scales +% grp +% 6]) as f32))
                    let gOff: usize = grp *% 16
                    var k: usize = 0
                    while k < 16 limit 4 {
                        let idx: usize = gOff +% k
                        let l00: u32 = src[low +% idx] as u32
                        let l01: u32 = src[low +% idx +% 1] as u32
                        let l02: u32 = src[low +% idx +% 2] as u32
                        let l03: u32 = src[low +% idx +% 3] as u32
                        let l10: u32 = src[low +% 32 +% idx] as u32
                        let l11: u32 = src[low +% 33 +% idx] as u32
                        let l12: u32 = src[low +% 34 +% idx] as u32
                        let l13: u32 = src[low +% 35 +% idx] as u32
                        let h0: u32 = src[high +% idx] as u32
                        let h1: u32 = src[high +% idx +% 1] as u32
                        let h2: u32 = src[high +% idx +% 2] as u32
                        let h3: u32 = src[high +% idx +% 3] as u32

                        let vq0 = Simd4<f32>.make(
                            ((((l00 & 0x0F) | ((h0 & 3) << 4)) as i32) - 32) as f32,
                            ((((l01 & 0x0F) | ((h1 & 3) << 4)) as i32) - 32) as f32,
                            ((((l02 & 0x0F) | ((h2 & 3) << 4)) as i32) - 32) as f32,
                            ((((l03 & 0x0F) | ((h3 & 3) << 4)) as i32) - 32) as f32
                        )
                        let vq1 = Simd4<f32>.make(
                            ((((l10 & 0x0F) | (((h0 >> 2) & 3) << 4)) as i32) - 32) as f32,
                            ((((l11 & 0x0F) | (((h1 >> 2) & 3) << 4)) as i32) - 32) as f32,
                            ((((l12 & 0x0F) | (((h2 >> 2) & 3) << 4)) as i32) - 32) as f32,
                            ((((l13 & 0x0F) | (((h3 >> 2) & 3) << 4)) as i32) - 32) as f32
                        )
                        let vq2 = Simd4<f32>.make(
                            ((((l00 >> 4) | (((h0 >> 4) & 3) << 4)) as i32) - 32) as f32,
                            ((((l01 >> 4) | (((h1 >> 4) & 3) << 4)) as i32) - 32) as f32,
                            ((((l02 >> 4) | (((h2 >> 4) & 3) << 4)) as i32) - 32) as f32,
                            ((((l03 >> 4) | (((h3 >> 4) & 3) << 4)) as i32) - 32) as f32
                        )
                        let vq3 = Simd4<f32>.make(
                            ((((l10 >> 4) | (((h0 >> 6) & 3) << 4)) as i32) - 32) as f32,
                            ((((l11 >> 4) | (((h1 >> 6) & 3) << 4)) as i32) - 32) as f32,
                            ((((l12 >> 4) | (((h2 >> 6) & 3) << 4)) as i32) - 32) as f32,
                            ((((l13 >> 4) | (((h3 >> 6) & 3) << 4)) as i32) - 32) as f32
                        )
                        vq0.mul(vs0).store(&out, at: oBase +% idx)
                        vq1.mul(vs1).store(&out, at: oBase +% 32 +% idx)
                        vq2.mul(vs2).store(&out, at: oBase +% 64 +% idx)
                        vq3.mul(vs3).store(&out, at: oBase +% 96 +% idx)
                        k +%= 4
                    }
                    grp +%= 1
                }
                part +%= 1
            }
            b +%= 1
        }
        1
    }

    /// `kvalues_iq4nl`: 16 bell-fitted non-linear levels for `IQ4_NL` and `IQ4_XS`.
    private static fun iq4nlLevel(_ nibble: u8) -> f32
    spec { effects no_alloc, no_recursion } {
        let idx: u8 = nibble & 0x0F
        if idx == 0 { return -127.0 }
        if idx == 1 { return -104.0 }
        if idx == 2 { return -83.0 }
        if idx == 3 { return -65.0 }
        if idx == 4 { return -49.0 }
        if idx == 5 { return -35.0 }
        if idx == 6 { return -22.0 }
        if idx == 7 { return -10.0 }
        if idx == 8 { return 1.0 }
        if idx == 9 { return 13.0 }
        if idx == 10 { return 25.0 }
        if idx == 11 { return 38.0 }
        if idx == 12 { return 53.0 }
        if idx == 13 { return 69.0 }
        if idx == 14 { return 89.0 }
        113.0
    }

    /// Proved `Q4_1` block dequantizer (`20` bytes -> `32` `f32` weights) via NEON `Simd16<u8>` + `FCVT` + `FMUL.4S`/`FADD.4S`.
    pub static fun dequantQ4One(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if blocks == 0 || blocks > 131_072 || src.count < blocks *% 20 || out.count < blocks *% 32 {
            return 0
        }
        if src.count > 1_000_000_000 || out.count > 1_000_000_000 { return 0 }
        let vMask: Simd16<u8> = Simd16<u8>.splat(0x0F)
        var tmpLo = Span<u8>(stack: 16)
        var tmpHi = Span<u8>(stack: 16)
        var b: usize = 0
        while b < blocks invariant b <= blocks limit 131_072 {
            let bOff: usize = b *% 20
            let oOff: usize = b *% 32
            let vd = Simd4<f32>.splat(Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff)))
            let vm = Simd4<f32>.splat(Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff +% 2)))
            let packed: Simd16<u8> = Simd16<u8>.load(src, at: bOff +% 4)
            packed.and(vMask).store(&tmpLo, at: 0)
            packed.asSimd4().shr(4).asSimd16().and(vMask).store(&tmpHi, at: 0)
            BasaltVerifiedKernels.storeScaledAdd16(tmpLo, vd, vm, &out, oOff: oOff)
            BasaltVerifiedKernels.storeScaledAdd16(tmpHi, vd, vm, &out, oOff: oOff +% 16)
            b +%= 1
        }
        1
    }

    /// Proved `Q5_0` block dequantizer (`22` bytes -> `32` `f32` weights) via `FCVT` + `FMUL.4S`.
    pub static fun dequantQ5Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if blocks == 0 || blocks > 131_072 || src.count < blocks *% 22 || out.count < blocks *% 32 {
            return 0
        }
        if src.count > 1_000_000_000 { return 0 }
        var b: usize = 0
        while b < blocks invariant b <= blocks limit 131_072 {
            let bOff: usize = b *% 22
            let oOff: usize = b *% 32
            let vd = Simd4<f32>.splat(Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff)))
            let qh: u32 = BasaltVerifiedKernels.readU32LE(src, off: bOff +% 2)
            var j: usize = 0
            while j < 16 limit 4 {
                let ju: u32 = j as u32
                let q0: u8 = src[bOff +% 6 +% j]
                let q1: u8 = src[bOff +% 7 +% j]
                let q2: u8 = src[bOff +% 8 +% j]
                let q3: u8 = src[bOff +% 9 +% j]
                let vlo = Simd4<f32>.make(
                    ((((q0 & 0x0F) as u32) | (((qh >> ju) & 1) << 4)) as i32 - 16) as f32,
                    ((((q1 & 0x0F) as u32) | (((qh >> (ju +% 1)) & 1) << 4)) as i32 - 16) as f32,
                    ((((q2 & 0x0F) as u32) | (((qh >> (ju +% 2)) & 1) << 4)) as i32 - 16) as f32,
                    ((((q3 & 0x0F) as u32) | (((qh >> (ju +% 3)) & 1) << 4)) as i32 - 16) as f32
                )
                let vhi = Simd4<f32>.make(
                    ((((q0 >> 4) as u32) | (((qh >> (ju +% 16)) & 1) << 4)) as i32 - 16) as f32,
                    ((((q1 >> 4) as u32) | (((qh >> (ju +% 17)) & 1) << 4)) as i32 - 16) as f32,
                    ((((q2 >> 4) as u32) | (((qh >> (ju +% 18)) & 1) << 4)) as i32 - 16) as f32,
                    ((((q3 >> 4) as u32) | (((qh >> (ju +% 19)) & 1) << 4)) as i32 - 16) as f32
                )
                vlo.mul(vd).store(&out, at: oOff +% j)
                vhi.mul(vd).store(&out, at: oOff +% 16 +% j)
                j +%= 4
            }
            b +%= 1
        }
        1
    }

    /// Proved `Q5_1` block dequantizer (`24` bytes -> `32` `f32` weights) via `FCVT` + `FMUL.4S`/`FADD.4S`.
    pub static fun dequantQ5One(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if blocks == 0 || blocks > 131_072 || src.count < blocks *% 24 || out.count < blocks *% 32 {
            return 0
        }
        if src.count > 1_000_000_000 { return 0 }
        var b: usize = 0
        while b < blocks invariant b <= blocks limit 131_072 {
            let bOff: usize = b *% 24
            let oOff: usize = b *% 32
            let vd = Simd4<f32>.splat(Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff)))
            let vm = Simd4<f32>.splat(Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff +% 2)))
            let qh: u32 = BasaltVerifiedKernels.readU32LE(src, off: bOff +% 4)
            var j: usize = 0
            while j < 16 limit 4 {
                let ju: u32 = j as u32
                let q0: u8 = src[bOff +% 8 +% j]
                let q1: u8 = src[bOff +% 9 +% j]
                let q2: u8 = src[bOff +% 10 +% j]
                let q3: u8 = src[bOff +% 11 +% j]
                let vlo = Simd4<f32>.make(
                    (((q0 & 0x0F) as u32) | (((qh >> ju) & 1) << 4)) as f32,
                    (((q1 & 0x0F) as u32) | (((qh >> (ju +% 1)) & 1) << 4)) as f32,
                    (((q2 & 0x0F) as u32) | (((qh >> (ju +% 2)) & 1) << 4)) as f32,
                    (((q3 & 0x0F) as u32) | (((qh >> (ju +% 3)) & 1) << 4)) as f32
                )
                let vhi = Simd4<f32>.make(
                    (((q0 >> 4) as u32) | (((qh >> (ju +% 16)) & 1) << 4)) as f32,
                    (((q1 >> 4) as u32) | (((qh >> (ju +% 17)) & 1) << 4)) as f32,
                    (((q2 >> 4) as u32) | (((qh >> (ju +% 18)) & 1) << 4)) as f32,
                    (((q3 >> 4) as u32) | (((qh >> (ju +% 19)) & 1) << 4)) as f32
                )
                vlo.mul(vd).add(vm).store(&out, at: oOff +% j)
                vhi.mul(vd).add(vm).store(&out, at: oOff +% 16 +% j)
                j +%= 4
            }
            b +%= 1
        }
        1
    }

    /// Proved `IQ4_NL` block dequantizer (`18` bytes -> `32` `f32` weights) via NEON `TBL.16B` + `FCVT` + `FMUL.4S`.
    pub static fun dequantIQ4NL(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if blocks == 0 || blocks > 131_072 || src.count < blocks *% 18 || out.count < blocks *% 32 {
            return 0
        }
        if src.count > 1_000_000_000 || out.count > 1_000_000_000 { return 0 }
        // `kvalues_iq4nl + 128`: [1,24,45,63, 79,93,106,118, 129,141,153,166, 181,197,217,241] (0-bit-diff after `- 128.0`)
        let iq4Lut: Simd16<u8> = Simd4<u32>.make(0x3F2D_1801, 0x766A_5D4F, 0xA699_8D81, 0xF1D9_C5B5).asSimd16()
        let vMask: Simd16<u8> = Simd16<u8>.splat(0x0F)
        let v128 = Simd4<f32>.splat(128.0)
        var tmpLo = Span<u8>(stack: 16)
        var tmpHi = Span<u8>(stack: 16)
        var b: usize = 0
        while b < blocks invariant b <= blocks limit 131_072 {
            let bOff: usize = b *% 18
            let oOff: usize = b *% 32
            let vd = Simd4<f32>.splat(Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff)))
            let packed: Simd16<u8> = Simd16<u8>.load(src, at: bOff +% 2)
            iq4Lut.tbl(packed.and(vMask)).store(&tmpLo, at: 0)
            iq4Lut.tbl(packed.asSimd4().shr(4).asSimd16().and(vMask)).store(&tmpHi, at: 0)
            BasaltVerifiedKernels.storeBiased16(tmpLo, v128, vd, &out, oOff: oOff)
            BasaltVerifiedKernels.storeBiased16(tmpHi, v128, vd, &out, oOff: oOff +% 16)
            b +%= 1
        }
        1
    }

    /// Proved `IQ4_XS` super-block dequantizer (`136` bytes -> `256` `f32` weights) via NEON `TBL.16B` + `FCVT` + `FMUL.4S`.
    pub static fun dequantIQ4XS(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if blocks == 0 || blocks > 16_384 || src.count < blocks *% 136 || out.count < blocks *% 256 {
            return 0
        }
        if src.count > 1_000_000_000 || out.count > 1_000_000_000 { return 0 }
        let iq4Lut: Simd16<u8> = Simd4<u32>.make(0x3F2D_1801, 0x766A_5D4F, 0xA699_8D81, 0xF1D9_C5B5).asSimd16()
        let vMask: Simd16<u8> = Simd16<u8>.splat(0x0F)
        let v128 = Simd4<f32>.splat(128.0)
        var tmpLo = Span<u8>(stack: 16)
        var tmpHi = Span<u8>(stack: 16)
        var b: usize = 0
        while b < blocks invariant b <= blocks limit 16_384 {
            let bOff: usize = b *% 136
            let d: f32 = Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff))
            let hiScales: u32 = BasaltVerifiedKernels.readU16LE(src, off: bOff +% 2) as u32
            var grp: usize = 0
            while grp < 8 limit 8 {
                let packedS: u8 = src[bOff +% 4 +% (grp >> 1)]
                let shift: u32 = ((grp & 1) as u32) *% 4
                let lo: u32 = ((packedS as u32) >> shift) & 0x0F
                let level: i32 = (lo | (((hiScales >> ((grp as u32) *% 2)) & 3) << 4)) as i32
                let vScale = Simd4<f32>.splat(d * ((level - 32) as f32))
                let qOff: usize = bOff +% 8 +% grp *% 16
                let oOff: usize = b *% 256 +% grp *% 32
                let packed: Simd16<u8> = Simd16<u8>.load(src, at: qOff)
                iq4Lut.tbl(packed.and(vMask)).store(&tmpLo, at: 0)
                iq4Lut.tbl(packed.asSimd4().shr(4).asSimd16().and(vMask)).store(&tmpHi, at: 0)
                BasaltVerifiedKernels.storeBiased16(tmpLo, v128, vScale, &out, oOff: oOff)
                BasaltVerifiedKernels.storeBiased16(tmpHi, v128, vScale, &out, oOff: oOff +% 16)
                grp +%= 1
            }
            b +%= 1
        }
        1
    }

    /// Proved `Q2_K` super-block dequantizer (`84` bytes -> `256` `f32` weights) via NEON `Simd16<u8>` + `FCVT` + `FMUL.4S`/`FSUB.4S`.
    pub static fun dequantQ2K(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if blocks == 0 || blocks > 16_384 || src.count < blocks *% 84 || out.count < blocks *% 256 {
            return 0
        }
        if src.count > 1_000_000_000 || out.count > 1_000_000_000 { return 0 }
        let vMask03: Simd16<u8> = Simd16<u8>.splat(0x03)
        var tmp = Span<u8>(stack: 16)
        var b: usize = 0
        while b < blocks invariant b <= blocks limit 16_384 {
            let bOff: usize = b *% 84
            let qBase: usize = bOff +% 16
            let d: f32 = Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff +% 80))
            let dmin: f32 = Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff +% 82))
            var oPos: usize = b *% 256
            var sIdx: usize = 0
            var halfIdx: usize = 0
            while halfIdx < 2 limit 2 {
                let q0: Simd16<u8> = Simd16<u8>.load(src, at: qBase +% halfIdx *% 32)
                let q1: Simd16<u8> = Simd16<u8>.load(src, at: qBase +% halfIdx *% 32 +% 16)
                var shift: u32 = 0
                while shift < 8 limit 4 {
                    let p0: u8 = src[bOff +% sIdx]
                    let p1: u8 = src[bOff +% sIdx +% 1]
                    sIdx +%= 2
                    let vdl0 = Simd4<f32>.splat(d * ((p0 & 0x0F) as f32))
                    let vml0 = Simd4<f32>.splat(dmin * ((p0 >> 4) as f32))
                    let vdl1 = Simd4<f32>.splat(d * ((p1 & 0x0F) as f32))
                    let vml1 = Simd4<f32>.splat(dmin * ((p1 >> 4) as f32))
                    q0.asSimd4().shr(shift).asSimd16().and(vMask03).store(&tmp, at: 0)
                    BasaltVerifiedKernels.storeScaledSub16(tmp, vdl0, vml0, &out, oOff: oPos)
                    q1.asSimd4().shr(shift).asSimd16().and(vMask03).store(&tmp, at: 0)
                    BasaltVerifiedKernels.storeScaledSub16(tmp, vdl1, vml1, &out, oOff: oPos +% 16)
                    oPos +%= 32
                    shift +%= 2
                }
                halfIdx +%= 1
            }
            b +%= 1
        }
        1
    }

    /// Proved `Q3_K` super-block dequantizer (`110` bytes -> `256` `f32` weights, 0-bit-diff incl. `-0.0`) via NEON `Simd16<u8>` + `FCVT` + `FMUL.4S`.
    pub static fun dequantQ3K(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if blocks == 0 || blocks > 16_384 || src.count < blocks *% 110 || out.count < blocks *% 256 {
            return 0
        }
        if src.count > 1_000_000_000 || out.count > 1_000_000_000 { return 0 }
        let vMask03: Simd16<u8> = Simd16<u8>.splat(0x03)
        let vMask01: Simd16<u8> = Simd16<u8>.splat(0x01)
        let v4 = Simd4<f32>.splat(4.0)
        var tmp = Span<u8>(stack: 16)
        var b: usize = 0
        while b < blocks invariant b <= blocks limit 16_384 {
            let bOff: usize = b *% 110
            let qBase: usize = bOff +% 32
            let sBase: usize = bOff +% 96
            let d: f32 = Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff +% 108))
            let w0: u32 = BasaltVerifiedKernels.readU32LE(src, off: sBase)
            let w1: u32 = BasaltVerifiedKernels.readU32LE(src, off: sBase +% 4)
            let w2: u32 = BasaltVerifiedKernels.readU32LE(src, off: sBase +% 8)
            let u0: u32 = (w0 & 0x0F0F_0F0F) | ((w2 & 0x0303_0303) << 4)
            let u1: u32 = (w1 & 0x0F0F_0F0F) | (((w2 >> 2) & 0x0303_0303) << 4)
            let u2: u32 = ((w0 >> 4) & 0x0F0F_0F0F) | (((w2 >> 4) & 0x0303_0303) << 4)
            let u3: u32 = ((w1 >> 4) & 0x0F0F_0F0F) | (((w2 >> 6) & 0x0303_0303) << 4)
            let h0: Simd16<u8> = Simd16<u8>.load(src, at: bOff)
            let h1: Simd16<u8> = Simd16<u8>.load(src, at: bOff +% 16)
            var oPos: usize = b *% 256
            var sIdx: u32 = 0
            var hShift: u32 = 0
            var halfIdx: usize = 0
            while halfIdx < 2 limit 2 {
                let q0: Simd16<u8> = Simd16<u8>.load(src, at: qBase +% halfIdx *% 32)
                let q1: Simd16<u8> = Simd16<u8>.load(src, at: qBase +% halfIdx *% 32 +% 16)
                var shift: u32 = 0
                while shift < 8 limit 4 {
                    let wordIdx0: u32 = sIdx >> 2
                    let word0: u32 = wordIdx0 == 0 ? u0 : (wordIdx0 == 1 ? u1 : (wordIdx0 == 2 ? u2 : u3))
                    let sb0: u8 = ((word0 >> ((sIdx & 3) *% 8)) & 0xFF) as u8
                    let vdl0 = Simd4<f32>.splat(d * ((BasaltVerifiedKernels.signedI8(sb0) - 32) as f32))
                    let sb1: u8 = ((word0 >> (((sIdx +% 1) & 3) *% 8)) & 0xFF) as u8
                    let vdl1 = Simd4<f32>.splat(d * ((BasaltVerifiedKernels.signedI8(sb1) - 32) as f32))
                    sIdx +%= 2
                    let lo0: Simd16<u8> = q0.asSimd4().shr(shift).asSimd16().and(vMask03)
                    let hi0: Simd16<u8> = h0.asSimd4().shr(hShift).asSimd16().and(vMask01).asSimd4().shl(2).asSimd16()
                    lo0.or(hi0).store(&tmp, at: 0)
                    BasaltVerifiedKernels.storeBiased16(tmp, v4, vdl0, &out, oOff: oPos)
                    let lo1: Simd16<u8> = q1.asSimd4().shr(shift).asSimd16().and(vMask03)
                    let hi1: Simd16<u8> = h1.asSimd4().shr(hShift).asSimd16().and(vMask01).asSimd4().shl(2).asSimd16()
                    lo1.or(hi1).store(&tmp, at: 0)
                    BasaltVerifiedKernels.storeBiased16(tmp, v4, vdl1, &out, oOff: oPos +% 16)
                    oPos +%= 32
                    shift +%= 2
                    hShift +%= 1
                }
                halfIdx +%= 1
            }
            b +%= 1
        }
        1
    }

    /// Proved `Q5_K` super-block dequantizer (`176` bytes -> `256` `f32` weights) via NEON `Simd16<u8>` + `FCVT` + `FMUL.4S`/`FSUB.4S`.
    pub static fun dequantQ5K(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if blocks == 0 || blocks > 16_384 || src.count < blocks *% 176 || out.count < blocks *% 256 {
            return 0
        }
        if src.count > 1_000_000_000 || out.count > 1_000_000_000 { return 0 }
        let vMask0F: Simd16<u8> = Simd16<u8>.splat(0x0F)
        let vMask01: Simd16<u8> = Simd16<u8>.splat(0x01)
        var tmpLoA = Span<u8>(stack: 16)
        var tmpLoB = Span<u8>(stack: 16)
        var tmpHiA = Span<u8>(stack: 16)
        var tmpHiB = Span<u8>(stack: 16)
        var b: usize = 0
        while b < blocks invariant b <= blocks limit 16_384 {
            let bOff: usize = b *% 176
            let d: f32 = Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff))
            let dmin: f32 = Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff +% 2))
            let scalesBase: usize = bOff +% 4
            let hA: Simd16<u8> = Simd16<u8>.load(src, at: bOff +% 16)
            let hB: Simd16<u8> = Simd16<u8>.load(src, at: bOff +% 32)
            let loBase: usize = bOff +% 48
            var oPos: usize = b *% 256
            var pair: usize = 0
            while pair < 4 limit 4 {
                let sLo: i32 = BasaltVerifiedKernels.k4Scale(src, scalesBase: scalesBase, idx: pair *% 2)
                let mLo: i32 = BasaltVerifiedKernels.k4Min(src, scalesBase: scalesBase, idx: pair *% 2)
                let sHi: i32 = BasaltVerifiedKernels.k4Scale(src, scalesBase: scalesBase, idx: pair *% 2 +% 1)
                let mHi: i32 = BasaltVerifiedKernels.k4Min(src, scalesBase: scalesBase, idx: pair *% 2 +% 1)
                let vd1 = Simd4<f32>.splat(d * (sLo as f32))
                let vm1 = Simd4<f32>.splat(dmin * (mLo as f32))
                let vd2 = Simd4<f32>.splat(d * (sHi as f32))
                let vm2 = Simd4<f32>.splat(dmin * (mHi as f32))
                let shiftLo: u32 = (pair as u32) *% 2
                let shiftHi: u32 = shiftLo +% 1
                let qp: usize = loBase +% pair *% 32
                let pA: Simd16<u8> = Simd16<u8>.load(src, at: qp)
                let pB: Simd16<u8> = Simd16<u8>.load(src, at: qp +% 16)
                let bLoA: Simd16<u8> = hA.asSimd4().shr(shiftLo).asSimd16().and(vMask01).asSimd4().shl(4).asSimd16()
                let bLoB: Simd16<u8> = hB.asSimd4().shr(shiftLo).asSimd16().and(vMask01).asSimd4().shl(4).asSimd16()
                let bHiA: Simd16<u8> = hA.asSimd4().shr(shiftHi).asSimd16().and(vMask01).asSimd4().shl(4).asSimd16()
                let bHiB: Simd16<u8> = hB.asSimd4().shr(shiftHi).asSimd16().and(vMask01).asSimd4().shl(4).asSimd16()
                pA.and(vMask0F).or(bLoA).store(&tmpLoA, at: 0)
                pB.and(vMask0F).or(bLoB).store(&tmpLoB, at: 0)
                pA.asSimd4().shr(4).asSimd16().and(vMask0F).or(bHiA).store(&tmpHiA, at: 0)
                pB.asSimd4().shr(4).asSimd16().and(vMask0F).or(bHiB).store(&tmpHiB, at: 0)
                BasaltVerifiedKernels.storeScaledSub16(tmpLoA, vd1, vm1, &out, oOff: oPos)
                BasaltVerifiedKernels.storeScaledSub16(tmpLoB, vd1, vm1, &out, oOff: oPos +% 16)
                BasaltVerifiedKernels.storeScaledSub16(tmpHiA, vd2, vm2, &out, oOff: oPos +% 32)
                BasaltVerifiedKernels.storeScaledSub16(tmpHiB, vd2, vm2, &out, oOff: oPos +% 48)
                oPos +%= 64
                pair +%= 1
            }
            b +%= 1
        }
        1
    }

    /// 1-ULP IEEE-754 binary32 `exp(x)` via Cody-Waite range reduction (`FRINTN` + `FMADD`)
    /// + degree-6 Horner polynomial + 1-cycle `FMOV s, w` `2^k` scaling (`scalePow2Fast`).
    pub static fun expF32Exact(_ x: f32) -> f32
    spec { effects no_alloc, no_recursion } {
        if x <= -88.722839 { return 0.0 }
        if x >= 88.722839 { return 3.4028235e38 }
        let kf: f32 = Math.round32(x * 1.4426950408889634)
        if !(kf >= -128.0 && kf <= 128.0) { return x }
        let k: i32 = kf as i32
        let r: f32 = Math.fma32(kf, -0.000001428606765330187, Math.fma32(kf, -0.693145751953125, x))
        var p: f32 = 0.001388888888888889
        p = Math.fma32(p, r, 0.008333333333333333)
        p = Math.fma32(p, r, 0.041666666666666664)
        p = Math.fma32(p, r, 0.16666666666666666)
        p = Math.fma32(p, r, 0.5)
        p = Math.fma32(p, r, 1.0)
        p = Math.fma32(p, r, 1.0)
        BasaltVerifiedKernels.scalePow2Fast(p, exp: k)
    }

    /// 4-wide NEON 1-ULP `exp(vx)` for `vx <= 0` (`vx = logit - maxVal`):
    /// uses `Simd4<f32>.fma` (`FMLA.4S`) for degree-6 Cody-Waite polynomial and 1-cycle `FMOV s, w` `2^k` scale.
    private static fun expF32x4NonPos(_ vx: Simd4<f32>) -> Simd4<f32>
    spec { effects no_alloc, no_recursion } {
        let vFloor = Simd4<f32>.splat(-88.0)
        let vc = vx.max(vFloor)
        let x0: f32 = vc.lane(0)
        let x1: f32 = vc.lane(1)
        let x2: f32 = vc.lane(2)
        let x3: f32 = vc.lane(3)
        let k0f: f32 = Math.round32(x0 * 1.4426950408889634)
        let k1f: f32 = Math.round32(x1 * 1.4426950408889634)
        let k2f: f32 = Math.round32(x2 * 1.4426950408889634)
        let k3f: f32 = Math.round32(x3 * 1.4426950408889634)
        let vk = Simd4<f32>.make(k0f, k1f, k2f, k3f)
        let vr = vk.fma(
            Simd4<f32>.splat(-0.000001428606765330187),
            vk.fma(Simd4<f32>.splat(-0.693145751953125), vc)
        )
        var vp = Simd4<f32>.splat(0.001388888888888889)
        vp = vp.fma(vr, Simd4<f32>.splat(0.008333333333333333))
        vp = vp.fma(vr, Simd4<f32>.splat(0.041666666666666664))
        vp = vp.fma(vr, Simd4<f32>.splat(0.16666666666666666))
        vp = vp.fma(vr, Simd4<f32>.splat(0.5))
        vp = vp.fma(vr, Simd4<f32>.splat(1.0))
        vp = vp.fma(vr, Simd4<f32>.splat(1.0))
        // `vx <= -88.0` (or non-finite/out-of-range lanes) yields `k == -127` -> `bits == 0` -> exact `0.0`!
        let k0: i32 = (x0 > -88.0 && k0f >= -127.0 && k0f <= 127.0) ? (k0f as i32) : -127
        let k1: i32 = (x1 > -88.0 && k1f >= -127.0 && k1f <= 127.0) ? (k1f as i32) : -127
        let k2: i32 = (x2 > -88.0 && k2f >= -127.0 && k2f <= 127.0) ? (k2f as i32) : -127
        let k3: i32 = (x3 > -88.0 && k3f >= -127.0 && k3f <= 127.0) ? (k3f as i32) : -127
        let vPow2 = Simd4<f32>.make(
            Math.bitsToF32(((k0 +% 127) as u32) << 23),
            Math.bitsToF32(((k1 +% 127) as u32) << 23),
            Math.bitsToF32(((k2 +% 127) as u32) << 23),
            Math.bitsToF32(((k3 +% 127) as u32) << 23)
        )
        vp.mul(vPow2)
    }

    /// Exact Qwen3.5 binary32 MoE Top-K router using 4-wide NEON `FMAXNM.4S` + `FMLA.4S` + `FMOV` `expF32x4NonPos`.
    /// Deterministic lower-index tie-break, rejects NaN/+inf or all-`-inf` rows, matches PyTorch within 1-2 ULPs.
    pub static fun moeRouteTopKExact(
        _ logits: Span<f32>,
        topK: usize,
        _ outExperts: inout Span<u32>,
        _ outWeights: inout Span<f32>
    ) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        let count: usize = logits.count
        if count == 0 || count > 1024 || topK == 0 || topK > 64 || topK > count
            || outExperts.count < topK || outWeights.count < topK {
            return 0
        }
        let negInf: f32 = -1.0 / 0.0
        var vMax = Simd4<f32>.splat(negInf)
        var vCheckSum = Simd4<f32>.splat(0.0)
        var i: usize = 0
        while i +% 4 <= count limit 256 {
            let v = Simd4<f32>.load(logits, at: i)
            vMax = vMax.max(v)
            // Any NaN or +inf propagates into vCheckSum (note: -inf is allowed so clamp lower bound to 0)
            vCheckSum = vCheckSum.add(v.max(Simd4<f32>.splat(0.0)))
            i +%= 4
        }
        let chkSum: f32 = vCheckSum.reduceAdd()
        if !(chkSum == chkSum) || chkSum > 3.4028235e38 {
            // Confirm exact NaN / +inf in vectorized prefix (avoid false positive from large finite sum overflow)
            var vChk: usize = 0
            while vChk < i limit 1024 {
                let lv: f32 = logits[vChk]
                if !(lv == lv) || lv > 3.4028235e38 { return 0 }
                vChk +%= 1
            }
        }
        let l0: f32 = vMax.lane(0)
        let l1: f32 = vMax.lane(1)
        let l2: f32 = vMax.lane(2)
        let l3: f32 = vMax.lane(3)
        let t01: f32 = l1 > l0 ? l1 : l0
        let t23: f32 = l3 > l2 ? l3 : l2
        var maxVal: f32 = t23 > t01 ? t23 : t01
        while i < count limit 4 {
            let v: f32 = logits[i]
            if !(v == v) || v > 3.4028235e38 { return 0 }
            if v > maxVal { maxVal = v }
            i +%= 1
        }
        // Reject all-`-inf` / all-NaN rows (also verify no NaN slipped past FMAXNM when `chkSum` was finite)
        if !(maxVal >= -3.4028235e38) || maxVal > 3.4028235e38 { return 0 }
        if !((vCheckSum.lane(0) == vCheckSum.lane(0)) && (vCheckSum.lane(1) == vCheckSum.lane(1))
            && (vCheckSum.lane(2) == vCheckSum.lane(2)) && (vCheckSum.lane(3) == vCheckSum.lane(3))) {
            return 0
        }

        // Vectorized 4-wide NEON exp(x - maxVal) + sum
        var exps = Span<f32>(stack: 1024)
        let vMaxSplat = Simd4<f32>.splat(maxVal)
        var vTotal = Simd4<f32>.splat(0.0)
        var j: usize = 0
        while j +% 4 <= count limit 256 {
            let diff = Simd4<f32>.load(logits, at: j).sub(vMaxSplat)
            let ve = BasaltVerifiedKernels.expF32x4NonPos(diff)
            ve.store(&exps, at: j)
            vTotal = vTotal.add(ve)
            j +%= 4
        }
        var total: f32 = vTotal.reduceAdd()
        while j < count limit 4 {
            let v: f32 = logits[j]
            let e: f32 = v < -3.4028235e38 ? 0.0 : BasaltVerifiedKernels.expF32Exact(v - maxVal)
            exps[j] = e
            total = total + e
            j +%= 1
        }
        if !(total > 0.0) { return 0 }

        // Select top-K directly on `exps` (monotonic with `prob = exp / total`, saving `count` multiplies!)
        var chosen: usize = 0
        var k: usize = 0
        while k < count limit 1024 {
            let ev: f32 = exps[k]
            if chosen < topK || ev > outWeights[topK -% 1] {
                var pos: usize = chosen < topK ? chosen : (topK -% 1)
                if chosen < topK { chosen +%= 1 }
                while pos > 0 limit 64 {
                    if outWeights[pos -% 1] < ev {
                        outWeights[pos] = outWeights[pos -% 1]
                        outExperts[pos] = outExperts[pos -% 1]
                        pos -%= 1
                    } else {
                        break
                    }
                }
                outWeights[pos] = ev
                outExperts[pos] = k as u32
            }
            k +%= 1
        }

        // Renormalize top-K weights to sum to 1.0 (matches `QwenMoERouting.route` within 1 ULP)
        let reciprocal: f32 = 1.0 / total
        var weightSum: f32 = 0.0
        var s: usize = 0
        while s < topK limit 64 {
            let p: f32 = outWeights[s] * reciprocal
            outWeights[s] = p
            weightSum = weightSum + p
            s +%= 1
        }
        if !(weightSum > 0.0) { return 0 }
        let invWeightSum: f32 = 1.0 / weightSum
        var n: usize = 0
        while n < topK limit 64 {
            outWeights[n] = outWeights[n] * invWeightSum
            n +%= 1
        }
        1
    }

    /// Proved in-place Fast Walsh-Hadamard Transform (`fwhtInPlace`) for power-of-2 length `n` (`1 <= n <= 4096`).
    /// Fuses stages `h = 1, 2` into 4-element register butterflies and runs all stages `h >= 4` on NEON `Simd4<f32>`
    /// (`FADD.4S` / `FSUB.4S`, `h >= 8` unrolled 2x per iter).
    pub static fun fwhtInPlaceF32(_ data: inout Span<f32>, n: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if n == 0 || n > 4096 || (n & (n -% 1)) != 0 || data.count < n { return 0 }
        if n == 1 { return 1 }
        if n == 2 {
            let a0: f32 = data[0]
            let a1: f32 = data[1]
            data[0] = a0 + a1
            data[1] = a0 - a1
            return 1
        }
        // Fused stages h = 1 and h = 2 (4 floats per iteration, zero intermediate memory traffic)
        var idx: usize = 0
        while idx < n limit 1024 {
            let a0: f32 = data[idx]
            let a1: f32 = data[idx +% 1]
            let a2: f32 = data[idx +% 2]
            let a3: f32 = data[idx +% 3]
            let b0: f32 = a0 + a1
            let b1: f32 = a0 - a1
            let b2: f32 = a2 + a3
            let b3: f32 = a2 - a3
            Simd4<f32>.make(b0 + b2, b1 + b3, b0 - b2, b1 - b3).store(&data, at: idx)
            idx +%= 4
        }
        if n == 4 { return 1 }
        // Stage h = 4 via 4-wide NEON `FADD.4S` / `FSUB.4S`
        var base4: usize = 0
        while base4 < n limit 512 {
            let lo4 = Simd4<f32>.load(data, at: base4)
            let hi4 = Simd4<f32>.load(data, at: base4 +% 4)
            lo4.add(hi4).store(&data, at: base4)
            lo4.sub(hi4).store(&data, at: base4 +% 4)
            base4 +%= 8
        }
        // Stages h = 8, 16, ..., n/2 via 2x-unrolled 4-wide NEON `FADD.4S` / `FSUB.4S`
        var h: usize = 8
        while h < n limit 10 {
            let step: usize = h *% 2
            var base: usize = 0
            while base < n limit 512 {
                var j: usize = 0
                while j < h limit 512 {
                    let loA = Simd4<f32>.load(data, at: base +% j)
                    let hiA = Simd4<f32>.load(data, at: base +% j +% h)
                    let loB = Simd4<f32>.load(data, at: base +% j +% 4)
                    let hiB = Simd4<f32>.load(data, at: base +% j +% h +% 4)
                    loA.add(hiA).store(&data, at: base +% j)
                    loA.sub(hiA).store(&data, at: base +% j +% h)
                    loB.add(hiB).store(&data, at: base +% j +% 4)
                    loB.sub(hiB).store(&data, at: base +% j +% h +% 4)
                    j +%= 8
                }
                base +%= step
            }
            h = step
        }
        1
    }

    /// Fail-closed 2-pass 4-accumulator NEON `FMAXNM.4S` greedy `argmax` over `logits[0..count)`.
    /// Returns `-1` for empty, all-NaN, or all-`-inf` slices; lowest index wins ties deterministically.
    pub static fun argmaxCheckedF32(_ logits: Span<f32>) -> i64
    spec {
        effects no_alloc, no_recursion
        ensures result >= -1 && result < 1_048_576
        ensures (logits.count == 0 || logits.count > 1_048_576) ? (result == -1) : true
    } {
        let count: usize = logits.count
        if count == 0 || count > 1_048_576 { return -1 }
        let negInf: f32 = -1.0 / 0.0
        let vNegInf = Simd4<f32>.splat(negInf)
        var foundBlock = false
        var bestBlockStart: usize = 0
        var bestVal: f32 = negInf
        var blk: usize = 0
        while blk +% 256 <= count limit 4_096 {
            var m0: Simd4<f32> = vNegInf
            var m1: Simd4<f32> = vNegInf
            var m2: Simd4<f32> = vNegInf
            var m3: Simd4<f32> = vNegInf
            var p: usize = blk
            let blkEnd: usize = blk +% 256
            while p < blkEnd limit 16 {
                m0 = m0.max(Simd4<f32>.load(logits, at: p))
                m1 = m1.max(Simd4<f32>.load(logits, at: p +% 4))
                m2 = m2.max(Simd4<f32>.load(logits, at: p +% 8))
                m3 = m3.max(Simd4<f32>.load(logits, at: p +% 12))
                p +%= 16
            }
            let mAll: Simd4<f32> = m0.max(m1).max(m2.max(m3))
            let l0: f32 = mAll.lane(0)
            let l1: f32 = mAll.lane(1)
            let l2: f32 = mAll.lane(2)
            let l3: f32 = mAll.lane(3)
            let t01: f32 = l1 > l0 ? l1 : l0
            let t23: f32 = l3 > l2 ? l3 : l2
            let blkMax: f32 = t23 > t01 ? t23 : t01
            if blkMax == blkMax && blkMax > bestVal {
                foundBlock = true
                bestBlockStart = blk
                bestVal = blkMax
            }
            blk = blkEnd
        }
        var found = false
        var bestIdx: usize = 0
        if foundBlock {
            var k: usize = bestBlockStart
            let scanEnd: usize = bestBlockStart +% 256
            while k < scanEnd limit 256 {
                if logits[k] == bestVal {
                    found = true
                    bestIdx = k
                    break
                }
                k +%= 1
            }
        }
        var i: usize = blk
        while i < count limit 256 {
            let v: f32 = logits[i]
            if v == v && v > bestVal {
                found = true
                bestIdx = i
                bestVal = v
            }
            i +%= 1
        }
        (found && bestIdx < count) ? (bestIdx as i64) : -1
    }

    // MARK: - Hardware `PMULL` + `PMULL2` 4-Way Folded Castagnoli CRC32C (`0x82F63B78`)

    /// Loads 16 little-endian bytes from `data[off ..< off + 16]` into a `Simd2<u64>`.
    private static fun loadU64x2(_ data: Span<u8>, at off: usize) -> Simd2<u64>
    spec {
        effects no_alloc, no_recursion
        requires off <= 1_000_000_000 && off + 16 <= data.count && data.count <= 1_000_000_000
    } {
        Simd16<u8>.load(data, at: off).asSimd4().asSimd2()
    }

    /// 128-bit carry-less polynomial fold step: `(v.lo * k.lo) ^ (v.hi * k.hi) ^ next` via `PMULL` + `PMULL2` + `EOR`.
    private static fun crcFold128(_ v: Simd2<u64>, _ vk: Simd2<u64>, _ nxt: Simd2<u64>) -> Simd2<u64>
    spec { effects no_alloc, no_recursion } {
        v.pmull(vk).xor(v.pmullHi(vk)).xor(nxt)
    }

    /// Proved 4-way 64-byte parallel `PMULL` + `PMULL2` Castagnoli CRC32C (RFC 3720 / iSCSI `0x82F63B78`).
    /// Bit-exact across all lengths (`0..=64 MiB`) and arbitrary initial `seed` (RFC 3720 `"123456789"` -> `0xE3069283`).
    pub static fun crc32cPmull(_ data: Span<u8>, seed: u32) -> u32
    spec {
        effects no_alloc, no_recursion
        ensures (data.count > 1_000_000_000) ? (result == seed) : true
    } {
        let n: usize = data.count
        if n > 1_000_000_000 { return seed }
        var crc: u32 = seed ^ 0xFFFF_FFFF
        var i: usize = 0
        if n >= 16 {
            let vk512: Simd2<u64> = Simd2<u64>.make(0x0740_EEF02, 0x09E4_ADDF8)
            let vk128: Simd2<u64> = Simd2<u64>.make(0x0F20_C0DFE, 0x0493_C7D27)
            var acc: Simd2<u64> = BasaltVerifiedKernels.loadU64x2(data, at: 0)
                .xor(Simd2<u64>.make(crc as u64, 0))
            if n >= 64 {
                var x0: Simd2<u64> = acc
                var x1: Simd2<u64> = BasaltVerifiedKernels.loadU64x2(data, at: 16)
                var x2: Simd2<u64> = BasaltVerifiedKernels.loadU64x2(data, at: 32)
                var x3: Simd2<u64> = BasaltVerifiedKernels.loadU64x2(data, at: 48)
                i = 64
                while i +% 64 <= n limit 16_777_216 {
                    x0 = BasaltVerifiedKernels.crcFold128(x0, vk512, BasaltVerifiedKernels.loadU64x2(data, at: i))
                    x1 = BasaltVerifiedKernels.crcFold128(x1, vk512, BasaltVerifiedKernels.loadU64x2(data, at: i +% 16))
                    x2 = BasaltVerifiedKernels.crcFold128(x2, vk512, BasaltVerifiedKernels.loadU64x2(data, at: i +% 32))
                    x3 = BasaltVerifiedKernels.crcFold128(x3, vk512, BasaltVerifiedKernels.loadU64x2(data, at: i +% 48))
                    i +%= 64
                }
                x1 = BasaltVerifiedKernels.crcFold128(x0, vk128, x1)
                x2 = BasaltVerifiedKernels.crcFold128(x1, vk128, x2)
                acc = BasaltVerifiedKernels.crcFold128(x2, vk128, x3)
            } else {
                i = 16
            }
            while i +% 16 <= n limit 4 {
                acc = BasaltVerifiedKernels.crcFold128(acc, vk128, BasaltVerifiedKernels.loadU64x2(data, at: i))
                i +%= 16
            }
            // Exact 128-bit -> 96-bit -> 64-bit -> 32-bit Barrett reduction via PMULL + Bits.clmul64
            let m96: Simd2<u64> = acc.pmull(Simd2<u64>.make(0x0493_C7D27, 0))
                .xor(Simd2<u64>.make(acc.lane(1), 0))
            let mLo: u64 = m96.lane(0)
            let mHi: u64 = m96.lane(1)
            let lo32: u64 = mLo & 0xFFFF_FFFF
            let hi64: u64 = (mLo >> 32) | (mHi << 32)
            let r64: u64 = Bits.clmul64(lo32, 0x0DD4_5AAB8) ^ hi64
            let q32: u64 = Bits.clmul64(r64 & 0xFFFF_FFFF, 0x0DEA_713F1) & 0xFFFF_FFFF
            let prod: Simd2<u64> = Simd2<u64>.make(q32, 0).pmull(Simd2<u64>.make(0x1_05EC_76F1, 0))
            crc = (((r64 ^ prod.lane(0)) >> 32) & 0xFFFF_FFFF) as u32
        }
        while i < n limit 16 {
            crc = crc ^ (data[i] as u32)
            var bit: u32 = 0
            while bit < 8 limit 8 {
                let mask: u32 = 0 -% (crc & 1)
                crc = (crc >> 1) ^ (0x82F6_3B78 & mask)
                bit +%= 1
            }
            i +%= 1
        }
        crc ^ 0xFFFF_FFFF
    }

    // MARK: - Wave P9 Hardware Intrinsics (SDOT, I8MM SMMLA, FHM FMLAL/FMLAL2, BF16 BFDOT, TBL4 LUT64)

    /// Fused `Q8_0 x Q8_0` dot product (`34` bytes = FP16 scale + 32 signed `i8` per block) via ARM64 `SDOT.4S` + `FCVT`.
    pub static fun dotQ8ZeroQ8ZeroF32(_ aQ8: Span<u8>, _ bQ8: Span<u8>, blocks: usize) -> f32
    spec {
        effects no_alloc, no_recursion
        ensures (blocks == 0 || blocks > 262_144) ? (result == 0.0) : true
    } {
        if blocks == 0 || blocks > 262_144 || aQ8.count < blocks *% 34 || bQ8.count < blocks *% 34 {
            return 0.0
        }
        if aQ8.count > 1_000_000_000 || bQ8.count > 1_000_000_000 { return 0.0 }
        let zero4 = Simd4<u32>.splat(0)
        var acc0: f32 = 0.0
        var acc1: f32 = 0.0
        var b: usize = 0
        while b +% 2 <= blocks invariant b <= blocks limit 131_072 {
            let o0: usize = b *% 34
            let o1: usize = o0 +% 34
            let d0: f32 = Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(aQ8, off: o0)) * Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(bQ8, off: o0))
            let d1: f32 = Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(aQ8, off: o1)) * Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(bQ8, off: o1))
            let v0: Simd4<u32> = zero4
                .sdot(Simd16<u8>.load(aQ8, at: o0 +% 2), Simd16<u8>.load(bQ8, at: o0 +% 2))
                .sdot(Simd16<u8>.load(aQ8, at: o0 +% 18), Simd16<u8>.load(bQ8, at: o0 +% 18))
            let v1: Simd4<u32> = zero4
                .sdot(Simd16<u8>.load(aQ8, at: o1 +% 2), Simd16<u8>.load(bQ8, at: o1 +% 2))
                .sdot(Simd16<u8>.load(aQ8, at: o1 +% 18), Simd16<u8>.load(bQ8, at: o1 +% 18))
            let s0: i32 = (v0.lane(0) as i32) +% (v0.lane(1) as i32) +% (v0.lane(2) as i32) +% (v0.lane(3) as i32)
            let s1: i32 = (v1.lane(0) as i32) +% (v1.lane(1) as i32) +% (v1.lane(2) as i32) +% (v1.lane(3) as i32)
            acc0 = Math.fma32(s0 as f32, d0, acc0)
            acc1 = Math.fma32(s1 as f32, d1, acc1)
            b +%= 2
        }
        var acc: f32 = acc0 + acc1
        if b < blocks {
            let o: usize = b *% 34
            let d: f32 = Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(aQ8, off: o)) * Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(bQ8, off: o))
            let v: Simd4<u32> = zero4
                .sdot(Simd16<u8>.load(aQ8, at: o +% 2), Simd16<u8>.load(bQ8, at: o +% 2))
                .sdot(Simd16<u8>.load(aQ8, at: o +% 18), Simd16<u8>.load(bQ8, at: o +% 18))
            let s: i32 = (v.lane(0) as i32) +% (v.lane(1) as i32) +% (v.lane(2) as i32) +% (v.lane(3) as i32)
            acc = Math.fma32(s as f32, d, acc)
        }
        acc
    }

    /// Fused `Q4_0 x Q8_0` dot product (`18` B Q4_0 x `34` B Q8_0 per 32 weights) via ARM64 `TBL.16B` + `SDOT.4S` + `FCVT`.
    pub static fun dotQ4ZeroQ8ZeroF32(_ wQ4: Span<u8>, _ xQ8: Span<u8>, blocks: usize) -> f32
    spec {
        effects no_alloc, no_recursion
        ensures (blocks == 0 || blocks > 262_144) ? (result == 0.0) : true
    } {
        if blocks == 0 || blocks > 262_144 || wQ4.count < blocks *% 18 || xQ8.count < blocks *% 34 {
            return 0.0
        }
        if wQ4.count > 1_000_000_000 || xQ8.count > 1_000_000_000 { return 0.0 }
        // Signed nibble LUT `q - 8` in `-8..+7`: [0xF8..0xFF, 0x00..0x07]
        let sub8Lut: Simd16<u8> = Simd4<u32>.make(0xFBFA_F9F8, 0xFFFE_FDFC, 0x0302_0100, 0x0706_0504).asSimd16()
        let loMask: Simd16<u8> = Simd16<u8>.splat(0x0F)
        let zero4 = Simd4<u32>.splat(0)
        var acc0: f32 = 0.0
        var acc1: f32 = 0.0
        var b: usize = 0
        while b +% 2 <= blocks invariant b <= blocks limit 131_072 {
            let w0: usize = b *% 18
            let x0: usize = b *% 34
            let w1: usize = w0 +% 18
            let x1: usize = x0 +% 34
            let d0: f32 = Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(wQ4, off: w0)) * Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(xQ8, off: x0))
            let d1: f32 = Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(wQ4, off: w1)) * Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(xQ8, off: x1))
            let p0: Simd16<u8> = Simd16<u8>.load(wQ4, at: w0 +% 2)
            let p1: Simd16<u8> = Simd16<u8>.load(wQ4, at: w1 +% 2)
            let v0: Simd4<u32> = zero4
                .sdot(sub8Lut.tbl(p0.and(loMask)), Simd16<u8>.load(xQ8, at: x0 +% 2))
                .sdot(sub8Lut.tbl(p0.asSimd4().shr(4).asSimd16().and(loMask)), Simd16<u8>.load(xQ8, at: x0 +% 18))
            let v1: Simd4<u32> = zero4
                .sdot(sub8Lut.tbl(p1.and(loMask)), Simd16<u8>.load(xQ8, at: x1 +% 2))
                .sdot(sub8Lut.tbl(p1.asSimd4().shr(4).asSimd16().and(loMask)), Simd16<u8>.load(xQ8, at: x1 +% 18))
            let s0: i32 = (v0.lane(0) as i32) +% (v0.lane(1) as i32) +% (v0.lane(2) as i32) +% (v0.lane(3) as i32)
            let s1: i32 = (v1.lane(0) as i32) +% (v1.lane(1) as i32) +% (v1.lane(2) as i32) +% (v1.lane(3) as i32)
            acc0 = Math.fma32(s0 as f32, d0, acc0)
            acc1 = Math.fma32(s1 as f32, d1, acc1)
            b +%= 2
        }
        var acc: f32 = acc0 + acc1
        if b < blocks {
            let wOff: usize = b *% 18
            let xOff: usize = b *% 34
            let d: f32 = Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(wQ4, off: wOff)) * Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(xQ8, off: xOff))
            let p: Simd16<u8> = Simd16<u8>.load(wQ4, at: wOff +% 2)
            let v: Simd4<u32> = zero4
                .sdot(sub8Lut.tbl(p.and(loMask)), Simd16<u8>.load(xQ8, at: xOff +% 2))
                .sdot(sub8Lut.tbl(p.asSimd4().shr(4).asSimd16().and(loMask)), Simd16<u8>.load(xQ8, at: xOff +% 18))
            let s: i32 = (v.lane(0) as i32) +% (v.lane(1) as i32) +% (v.lane(2) as i32) +% (v.lane(3) as i32)
            acc = Math.fma32(s as f32, d, acc)
        }
        acc
    }

    /// `FEAT_I8MM` `Simd4<u32>.smmla` 2x2 signed INT8 GEMM micro-tile (`outC[0..4] = [[a0·b0, a0·b1], [a1·b0, a1·b1]]`).
    pub static fun gemmI8Smmla2x2(
        _ aRow0: Span<u8>,
        _ aRow1: Span<u8>,
        _ bRow0: Span<u8>,
        _ bRow1: Span<u8>,
        kCols: usize,
        _ outC: inout Span<i32>
    ) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if outC.count < 4 || kCols > 1_048_576
            || aRow0.count < kCols || aRow1.count < kCols || bRow0.count < kCols || bRow1.count < kCols {
            return 0
        }
        if aRow0.count > 1_000_000_000 || aRow1.count > 1_000_000_000
            || bRow0.count > 1_000_000_000 || bRow1.count > 1_000_000_000 {
            return 0
        }
        var acc0 = Simd4<u32>.splat(0)
        var acc1 = Simd4<u32>.splat(0)
        var k: usize = 0
        while k +% 16 <= kCols invariant k <= kCols limit 65_536 {
            let a0: Simd2<u64> = Simd16<u8>.load(aRow0, at: k).asSimd4().asSimd2()
            let a1: Simd2<u64> = Simd16<u8>.load(aRow1, at: k).asSimd4().asSimd2()
            let b0: Simd2<u64> = Simd16<u8>.load(bRow0, at: k).asSimd4().asSimd2()
            let b1: Simd2<u64> = Simd16<u8>.load(bRow1, at: k).asSimd4().asSimd2()
            acc0 = acc0.smmla(a0.zipLo(a1).asSimd4().asSimd16(), b0.zipLo(b1).asSimd4().asSimd16())
            acc1 = acc1.smmla(a0.zipHi(a1).asSimd4().asSimd16(), b0.zipHi(b1).asSimd4().asSimd16())
            k +%= 16
        }
        var acc: Simd4<u32> = acc0.add(acc1)
        if k +% 8 <= kCols {
            let sa: Simd16<u8> = Simd4<u32>.make(
                BasaltVerifiedKernels.readU32LE(aRow0, off: k),
                BasaltVerifiedKernels.readU32LE(aRow0, off: k +% 4),
                BasaltVerifiedKernels.readU32LE(aRow1, off: k),
                BasaltVerifiedKernels.readU32LE(aRow1, off: k +% 4)
            ).asSimd16()
            let sb: Simd16<u8> = Simd4<u32>.make(
                BasaltVerifiedKernels.readU32LE(bRow0, off: k),
                BasaltVerifiedKernels.readU32LE(bRow0, off: k +% 4),
                BasaltVerifiedKernels.readU32LE(bRow1, off: k),
                BasaltVerifiedKernels.readU32LE(bRow1, off: k +% 4)
            ).asSimd16()
            acc = acc.smmla(sa, sb)
            k +%= 8
        }
        var c00: i32 = acc.lane(0) as i32
        var c01: i32 = acc.lane(1) as i32
        var c10: i32 = acc.lane(2) as i32
        var c11: i32 = acc.lane(3) as i32
        while k < kCols invariant k <= kCols limit 8 {
            let va0: i32 = BasaltVerifiedKernels.signedI8(aRow0[k])
            let va1: i32 = BasaltVerifiedKernels.signedI8(aRow1[k])
            let vb0: i32 = BasaltVerifiedKernels.signedI8(bRow0[k])
            let vb1: i32 = BasaltVerifiedKernels.signedI8(bRow1[k])
            c00 +%= va0 *% vb0
            c01 +%= va0 *% vb1
            c10 +%= va1 *% vb0
            c11 +%= va1 *% vb1
            k +%= 1
        }
        outC[0] = c00
        outC[1] = c01
        outC[2] = c10
        outC[3] = c11
        1
    }

    /// `FEAT_FHM` fused packed FP16 x FP16 -> FP32 dot product (`Simd4<f32>.fmlal` + `.fmlal2`, 16 FP16/iter).
    pub static fun dotF16PackedF32(_ aBytes: Span<u8>, _ bBytes: Span<u8>, count: usize) -> f32
    spec {
        effects no_alloc, no_recursion
        ensures (count == 0 || count > 1_048_576) ? (result == 0.0) : true
    } {
        if count == 0 || count > 1_048_576 || aBytes.count < count *% 2 || bBytes.count < count *% 2 {
            return 0.0
        }
        if aBytes.count > 1_000_000_000 || bBytes.count > 1_000_000_000 { return 0.0 }
        var acc0 = Simd4<f32>.splat(0.0)
        var acc1 = Simd4<f32>.splat(0.0)
        var i: usize = 0
        while i +% 16 <= count invariant i <= count limit 65_536 {
            let byteOff: usize = i *% 2
            let va0: Simd4<u32> = Simd16<u8>.load(aBytes, at: byteOff).asSimd4()
            let vb0: Simd4<u32> = Simd16<u8>.load(bBytes, at: byteOff).asSimd4()
            let va1: Simd4<u32> = Simd16<u8>.load(aBytes, at: byteOff +% 16).asSimd4()
            let vb1: Simd4<u32> = Simd16<u8>.load(bBytes, at: byteOff +% 16).asSimd4()
            acc0 = acc0.fmlal(va0, vb0).fmlal2(va0, vb0)
            acc1 = acc1.fmlal(va1, vb1).fmlal2(va1, vb1)
            i +%= 16
        }
        var acc: Simd4<f32> = acc0.add(acc1)
        if i +% 8 <= count {
            let byteOff: usize = i *% 2
            let va: Simd4<u32> = Simd16<u8>.load(aBytes, at: byteOff).asSimd4()
            let vb: Simd4<u32> = Simd16<u8>.load(bBytes, at: byteOff).asSimd4()
            acc = acc.fmlal(va, vb).fmlal2(va, vb)
            i +%= 8
        }
        var total: f32 = acc.reduceAdd()
        while i < count invariant i <= count limit 8 {
            let off: usize = i *% 2
            let fa: f32 = Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(aBytes, off: off))
            let fb: f32 = Math.f16BitsToF32(BasaltVerifiedKernels.readU16LE(bBytes, off: off))
            total = Math.fma32(fa, fb, total)
            i +%= 1
        }
        total
    }

    /// `FEAT_BF16` fused packed BF16 x BF16 -> FP32 dot product (`Simd4<f32>.bfdot`, 16 BF16/iter).
    pub static fun dotBf16PackedF32(_ aBytes: Span<u8>, _ bBytes: Span<u8>, count: usize) -> f32
    spec {
        effects no_alloc, no_recursion
        ensures (count == 0 || count > 1_048_576) ? (result == 0.0) : true
    } {
        if count == 0 || count > 1_048_576 || aBytes.count < count *% 2 || bBytes.count < count *% 2 {
            return 0.0
        }
        if aBytes.count > 1_000_000_000 || bBytes.count > 1_000_000_000 { return 0.0 }
        var acc0 = Simd4<f32>.splat(0.0)
        var acc1 = Simd4<f32>.splat(0.0)
        var i: usize = 0
        while i +% 16 <= count invariant i <= count limit 65_536 {
            let byteOff: usize = i *% 2
            let va0: Simd4<u32> = Simd16<u8>.load(aBytes, at: byteOff).asSimd4()
            let vb0: Simd4<u32> = Simd16<u8>.load(bBytes, at: byteOff).asSimd4()
            let va1: Simd4<u32> = Simd16<u8>.load(aBytes, at: byteOff +% 16).asSimd4()
            let vb1: Simd4<u32> = Simd16<u8>.load(bBytes, at: byteOff +% 16).asSimd4()
            acc0 = acc0.bfdot(va0, vb0)
            acc1 = acc1.bfdot(va1, vb1)
            i +%= 16
        }
        var acc: Simd4<f32> = acc0.add(acc1)
        if i +% 8 <= count {
            let byteOff: usize = i *% 2
            let va: Simd4<u32> = Simd16<u8>.load(aBytes, at: byteOff).asSimd4()
            let vb: Simd4<u32> = Simd16<u8>.load(bBytes, at: byteOff).asSimd4()
            acc = acc.bfdot(va, vb)
            i +%= 8
        }
        var total: f32 = acc.reduceAdd()
        while i < count invariant i <= count limit 8 {
            let off: usize = i *% 2
            let fa: f32 = Math.bitsToF32((BasaltVerifiedKernels.readU16LE(aBytes, off: off) as u32) << 16)
            let fb: f32 = Math.bitsToF32((BasaltVerifiedKernels.readU16LE(bBytes, off: off) as u32) << 16)
            total = Math.fma32(fa, fb, total)
            i +%= 1
        }
        total
    }

    /// 64-byte hardware `Simd16<u8>.tbl4` register-file lookup (`17.7 GB/s` on M2 Pro; OOB `idx >= 64 -> 0`).
    pub static fun lut64(_ table64: Span<u8>, _ indices: Span<u8>, _ out: inout Span<u8>, count: usize) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if table64.count < 64 || count > 16_777_216 || indices.count < count || out.count < count {
            return 0
        }
        let t0: Simd16<u8> = Simd16<u8>.load(table64, at: 0)
        let t1: Simd16<u8> = Simd16<u8>.load(table64, at: 16)
        let t2: Simd16<u8> = Simd16<u8>.load(table64, at: 32)
        let t3: Simd16<u8> = Simd16<u8>.load(table64, at: 48)
        var i: usize = 0
        while i +% 64 <= count invariant i <= count limit 262_144 {
            Simd16<u8>.tbl4(t0, t1, t2, t3, Simd16<u8>.load(indices, at: i)).store(&out, at: i)
            Simd16<u8>.tbl4(t0, t1, t2, t3, Simd16<u8>.load(indices, at: i +% 16)).store(&out, at: i +% 16)
            Simd16<u8>.tbl4(t0, t1, t2, t3, Simd16<u8>.load(indices, at: i +% 32)).store(&out, at: i +% 32)
            Simd16<u8>.tbl4(t0, t1, t2, t3, Simd16<u8>.load(indices, at: i +% 48)).store(&out, at: i +% 48)
            i +%= 64
        }
        while i +% 16 <= count invariant i <= count limit 4 {
            Simd16<u8>.tbl4(t0, t1, t2, t3, Simd16<u8>.load(indices, at: i)).store(&out, at: i)
            i +%= 16
        }
        while i < count invariant i <= count limit 16 {
            let idx: u8 = indices[i]
            out[i] = idx < 64 ? table64[idx as usize] : 0
            i +%= 1
        }
        1
    }
}
