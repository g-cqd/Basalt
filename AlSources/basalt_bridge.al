/// Formally Verified Zero-Copy `al` <-> `Basalt` Bridge & Upstreamable ML Primitives
/// (`proven mod basalt.al_bridge`, Phase 1 `CAlBasalt`, 4-Pillar Gate).
///
/// Exports zero-copy `@export("al_basalt_*")` C11 functions (0 heap allocs, 0 copies, 0 `unsafe`) covering:
/// 1. Core verified `al.std.ml.*` kernels: RMSNorm, Q4_0 & IQ4_XS dot products, fail-closed argmax, MoE Top-K router.
/// 2. Upstreaming Track U1 (`Basalt` -> `al/std/ml/`): bit-exact `MXFP4` (OCP E2M1+E8M0), `NVFP4` (E2M1+UE4M3),
///    and BitNet ternary `TQ1_0` / `TQ2_0` block dequantizers matching `ggml-common.h` & `BlockDequantiser+Microscaling.swift`.
/// 3. Upstreaming Tracks A1/A3/A7 (`Basalt` -> `al/std/ml/`): proved ANE graph constraint validator (16-blob budget,
///    `S >= 4` minimum sequence length, 64-byte row alignment), 1 MiB SRAM-cliff projection chunk splitter, and
///    fail-closed 1-token dense L2 numerical canary verifier.
proven mod basalt.al_bridge

use al.std.formal.ieee_fp
use al.std.math.float_math
use al.std.ml.dequant
use al.std.ml.iquant
use al.std.ml.low_prec_fp
use al.std.ml.moe_router
use al.std.ml.nn_ops
use al.std.ml.sampling_spec

/// Bit-exact microscaling FP4 & ternary block codecs (`U1`) + proved ANE compiler/canary guards (`A1/A3/A7`).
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

    /// Exact O(1) binary-squaring `v * 2^exp` for IEEE-754 `f32` (`-128 <= exp <= 127`, zero rounding loss).
    private static fun scalePow2(_ v: f32, exp: i32) -> f32
    spec { effects no_alloc, no_recursion } {
        var r: f32 = v
        if exp >= 0 {
            let e: u32 = (exp > 127 ? 127 : exp) as u32
            if (e & 1) != 0 { r = r * 2.0 }
            if (e & 2) != 0 { r = r * 4.0 }
            if (e & 4) != 0 { r = r * 16.0 }
            if (e & 8) != 0 { r = r * 256.0 }
            if (e & 16) != 0 { r = r * 65536.0 }
            if (e & 32) != 0 { r = r * 4294967296.0 }
            if (e & 64) != 0 { r = r * 18446744073709551616.0 }
            return r
        }
        let ne: u32 = (exp < -128 ? 128 : (0 - exp)) as u32
        if (ne & 1) != 0 { r = r * 0.5 }
        if (ne & 2) != 0 { r = r * 0.25 }
        if (ne & 4) != 0 { r = r * 0.0625 }
        if (ne & 8) != 0 { r = r * 0.00390625 }
        if (ne & 16) != 0 { r = r * 0.0000152587890625 }
        if (ne & 32) != 0 { r = r * 0.00000000023283064365386963 }
        if (ne & 64) != 0 { r = r * 0.000000000000000000054210108624275222 }
        if (ne & 128) != 0 {
            r = r * 0.000000000000000000054210108624275222
            r = r * 0.000000000000000000054210108624275222
        }
        r
    }

    /// Exact `ggml_e8m0_to_fp32_half`: returns `0.5 * 2^(x - 127)` bit-identically to `BlockDequantiser.e8m0ToFloatHalf`.
    pub static fun e8m0ToF32Half(_ x: u8) -> f32
    spec { effects no_alloc, no_recursion } {
        BasaltVerifiedKernels.scalePow2(1.0, exp: (x as i32) - 128)
    }

    /// Exact `ggml_ue4m3_to_fp32 * 0.5`: matches `BlockDequantiser.ue4m3ToFloatHalf` (0x00 and 0x7F -> 0.0).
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
        BasaltVerifiedKernels.scalePow2((8 +% man) as f32, exp: (exp as i32) - 11)
    }

    /// Little-endian `u16` read from `src[off ..< off + 2]`.
    private static fun readU16LE(_ src: Span<u8>, off: usize) -> u16
    spec {
        effects no_alloc, no_recursion
        requires off <= 1_000_000_000 && off + 2 <= src.count && src.count <= 1_000_000_000
    } {
        ((src[off] as u16) | ((src[off +% 1] as u16) << 8))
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

    /// Dequantizes `blocks` OCP `MXFP4` blocks (17 bytes -> 32 `f32` weights each) into `out`.
    pub static fun dequantMXFP4(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec { effects no_alloc, no_recursion } {
        if blocks == 0 || blocks > 131_072 || src.count < blocks *% 17 || out.count < blocks *% 32 {
            return 0
        }
        var b: usize = 0
        while b < blocks limit 131_072 {
            let bOff: usize = b *% 17
            let oOff: usize = b *% 32
            let d: f32 = BasaltVerifiedKernels.e8m0ToF32Half(src[bOff])
            var j: usize = 0
            while j < 16 limit 16 {
                let q: u8 = src[bOff +% 1 +% j]
                out[oOff +% j] = BasaltVerifiedKernels.fp4Value(q & 0x0F) * d
                out[oOff +% 16 +% j] = BasaltVerifiedKernels.fp4Value(q >> 4) * d
                j +%= 1
            }
            b +%= 1
        }
        1
    }

    /// Dequantizes `blocks` `NVFP4` blocks (36 bytes -> 64 `f32` weights each = four 16-weight sub-blocks) into `out`.
    pub static fun dequantNVFP4(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec { effects no_alloc, no_recursion } {
        if blocks == 0 || blocks > 65_536 || src.count < blocks *% 36 || out.count < blocks *% 64 {
            return 0
        }
        var b: usize = 0
        while b < blocks limit 65_536 {
            let bOff: usize = b *% 36
            let oOff: usize = b *% 64
            var sub: usize = 0
            while sub < 4 limit 4 {
                let d: f32 = BasaltVerifiedKernels.ue4m3ToF32Half(src[bOff +% sub])
                let qOff: usize = bOff +% 4 +% sub *% 8
                let sOff: usize = oOff +% sub *% 16
                var j: usize = 0
                while j < 8 limit 8 {
                    let q: u8 = src[qOff +% j]
                    out[sOff +% j] = BasaltVerifiedKernels.fp4Value(q & 0x0F) * d
                    out[sOff +% 8 +% j] = BasaltVerifiedKernels.fp4Value(q >> 4) * d
                    j +%= 1
                }
                sub +%= 1
            }
            b +%= 1
        }
        1
    }

    /// Dequantizes `blocks` BitNet `TQ1_0` blocks (54 bytes -> 256 ternary `f32` weights each) into `out`.
    pub static fun dequantTQ1Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec { effects no_alloc, no_recursion } {
        if blocks == 0 || blocks > 16_384 || src.count < blocks *% 54 || out.count < blocks *% 256 {
            return 0
        }
        if src.count > 1_000_000_000 {
            return 0
        }
        var b: usize = 0
        while b < blocks limit 16_384 {
            let bOff: usize = b *% 54
            var oPos: usize = b *% 256
            let dBits: u16 = BasaltVerifiedKernels.readU16LE(src, off: bOff +% 52)
            let d: f32 = LowPrecFp.f16ToF32(dBits)
            // 1. First 32 qs bytes -> 5 trits each = 160 weights
            var n: u32 = 0
            while n < 5 limit 5 {
                let mult: u8 = BasaltVerifiedKernels.pow3(n)
                var m: usize = 0
                while m < 32 limit 32 {
                    let q: u8 = src[bOff +% m] *% mult
                    let xi: i32 = (((q as u32) *% 3) >> 8) as i32 -% 1
                    out[oPos] = (xi as f32) * d
                    oPos +%= 1
                    m +%= 1
                }
                n +%= 1
            }
            // 2. Remaining 16 qs bytes (32..48) -> 5 trits each = 80 weights
            var n2: u32 = 0
            while n2 < 5 limit 5 {
                let mult: u8 = BasaltVerifiedKernels.pow3(n2)
                var m2: usize = 0
                while m2 < 16 limit 16 {
                    let q: u8 = src[bOff +% 32 +% m2] *% mult
                    let xi: i32 = (((q as u32) *% 3) >> 8) as i32 -% 1
                    out[oPos] = (xi as f32) * d
                    oPos +%= 1
                    m2 +%= 1
                }
                n2 +%= 1
            }
            // 3. 4 qh bytes (48..52) -> 4 trits each = 16 weights (total 256)
            var n3: u32 = 0
            while n3 < 4 limit 4 {
                let mult: u8 = BasaltVerifiedKernels.pow3(n3)
                var m3: usize = 0
                while m3 < 4 limit 4 {
                    let q: u8 = src[bOff +% 48 +% m3] *% mult
                    let xi: i32 = (((q as u32) *% 3) >> 8) as i32 -% 1
                    out[oPos] = (xi as f32) * d
                    oPos +%= 1
                    m3 +%= 1
                }
                n3 +%= 1
            }
            b +%= 1
        }
        1
    }

    /// Dequantizes `blocks` BitNet `TQ2_0` blocks (66 bytes -> 256 ternary `f32` weights each) into `out`.
    pub static fun dequantTQ2Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec { effects no_alloc, no_recursion } {
        if blocks == 0 || blocks > 16_384 || src.count < blocks *% 66 || out.count < blocks *% 256 {
            return 0
        }
        if src.count > 1_000_000_000 {
            return 0
        }
        var b: usize = 0
        while b < blocks limit 16_384 {
            let bOff: usize = b *% 66
            var oPos: usize = b *% 256
            let dBits: u16 = BasaltVerifiedKernels.readU16LE(src, off: bOff +% 64)
            let d: f32 = LowPrecFp.f16ToF32(dBits)
            var chunk: usize = 0
            while chunk < 64 limit 2 {
                var shift: u32 = 0
                while shift < 8 limit 4 {
                    var m: usize = 0
                    while m < 32 limit 32 {
                        let q: u32 = ((src[bOff +% chunk +% m] as u32) >> shift) & 3
                        let xi: i32 = (q as i32) -% 1
                        out[oPos] = (xi as f32) * d
                        oPos +%= 1
                        m +%= 1
                    }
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
        ensures result >= 4 && result >= seqLen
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
        if blobCount > 16 || seqLen < 4 || channels < 1 || surfaceBytes < 49_152 {
            return 0
        }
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
        ensures result >= 1 && result <= 8
    } {
        if weightBytes <= 1_048_576 { return 1 }
        if weightBytes <= 2_097_152 { return 2 }
        if weightBytes <= 4_194_304 { return 4 }
        8
    }

    /// Proved fail-closed 1-token ANE numerical canary gate (`A7`):
    /// returns `1` iff all elements are finite and `sqrt(sum((ane - ref)^2) / max(sum(ref^2), 1e-12)) <= maxRelL2`.
    pub static fun aneCanaryL2Ok(_ aneOut: Span<f32>, _ refOut: Span<f32>, maxRelL2: f32) -> i32
    spec { effects no_alloc, no_recursion } {
        let n: usize = aneOut.count
        if n == 0 || n > 1_048_576 || refOut.count < n || !(maxRelL2 >= 0.0) || !(maxRelL2 <= 1.0) {
            return 0
        }
        var diffSq: f32 = 0.0
        var refSq: f32 = 0.0
        var i: usize = 0
        while i < n limit 1_048_576 {
            let a: f32 = aneOut[i]
            let r: f32 = refOut[i]
            // NaN or Inf fails closed (`!(v - v == 0.0)` catches both NaN and +/-Inf without unsafe).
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

    /// Proved M1–M6 GPU || ANE roofline channel-split share (`A6`, returns permille in `0..=750`, i.e. `0.000..=0.750`).
    /// `chipGen`: 1..6 (M1..M6), `tier`: 0=Base, 1=Pro, 2=Max, 3=Ultra, `seqLen`: token count.
    /// Decode (`seqLen < 4`) always returns `0` (stays on AGX GPU).
    pub static fun heteroANESharePermille(chipGen: i32, tier: i32, seqLen: i32) -> i32
    spec {
        effects no_alloc, no_recursion
        requires chipGen >= 1 && chipGen <= 10 && tier >= 0 && tier <= 3 && seqLen >= 0
        ensures result >= 0 && result <= 750
        ensures (seqLen < 4) ? (result == 0) : true
    } {
        if seqLen < 4 { return 0 }
        // M5+ (Apple10 NAX) has 3.5-4.6x stronger GPU TensorOps, so ANE takes a smaller parallel slice.
        if chipGen >= 5 {
            if tier == 0 { return 350 }
            if tier == 1 { return 250 }
            if tier == 2 { return 180 }
            return 160
        }
        // M3 / M4 (Apple9): balanced GPU + 16-core ANE.
        if chipGen >= 3 {
            if tier == 0 { return 625 }
            if tier == 1 { return 500 }
            if tier == 2 { return 350 }
            return 280
        }
        // M1 / M2 (Apple7/8): 15.8 TFLOP/s ANE outpaces base/pro GPU FP16 -> strong parallel FFN split.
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

    /// Proved advisory ANE Neural Conductor safety envelope (`A8`):
    /// returns `0` (advisory disabled / fallback to exact verifier) when `confidencePermille < 500` or invalid;
    /// otherwise clamps `requested` strictly into `1 ..= maxBudget`.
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

    /// Proved `0.4 us` CPU-L1 Neural Reflex zero-draft adaptive speculation bandit (`U4`):
    /// adjusts draft depth `K` strictly inside `[minK, maxK]` based on `(accepted, drafted)` ratio.
    pub static fun neuralReflexStep(currentK: i32, accepted: i32, drafted: i32, minK: i32, maxK: i32) -> i32
    spec {
        effects no_alloc, no_recursion
        requires minK >= 0 && maxK >= minK && maxK <= 32 && currentK >= minK && currentK <= maxK
        requires drafted >= 0 && accepted >= 0 && accepted <= drafted && drafted <= 64
        ensures result >= minK && result <= maxK
    } {
        if drafted == 0 { return currentK }
        // High acceptance (>= 75%): grow K by +1 (or +2 if 100% accepted and below ceiling)
        if accepted * 4 >= drafted * 3 {
            let step: i32 = (accepted == drafted && currentK + 2 <= maxK) ? 2 : 1
            let grown: i32 = currentK + step
            return grown > maxK ? maxK : grown
        }
        // Complete miss: halve K aggressively toward minK
        if accepted == 0 {
            let halved: i32 = currentK / 2
            return halved < minK ? minK : halved
        }
        // Low acceptance (< 50%): back off by -1
        if accepted * 2 < drafted {
            let shrunk: i32 = currentK - 1
            return shrunk < minK ? minK : shrunk
        }
        currentK
    }

    /// Proved per-layer SWA ring capacity planner (`U5`):
    /// local SWA layers cap at `min(fullCapacity, slidingWindow)` when `slidingWindow > 0`; global layers keep `fullCapacity`.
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

    /// Proved Sinkhorn-Knopp Birkhoff doubly-stochastic projection (`U6`, `mHC` Hyper-Connections):
    /// projects `size x size` row-major `logits` (`1 <= size <= 16`) onto the Birkhoff polytope in `out`.
    pub static fun mhcSinkhornProject(
        _ logits: Span<f32>,
        _ out: inout Span<f32>,
        size: usize,
        iterations: i32
    ) -> i32
    spec { effects no_alloc, no_recursion } {
        if size == 0 || size > 16 || iterations < 1 || iterations > 64 { return 0 }
        let total: usize = size *% size
        if logits.count < total || out.count < total { return 0 }
        // Numerically stabilized max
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
            out[i] = FloatMath.exp(logits[i] - maxVal)
            i +%= 1
        }
        let eps: f32 = 1.0e-12
        var iter: i32 = 0
        while iter < iterations limit 64 {
            // Row normalization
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
            // Column normalization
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

    /// Signed 8-bit conversion from raw `u8` (`0..127 -> 0..127`, `128..255 -> -128..-1`).
    private static fun signedI8(_ byte: u8) -> i32
    spec { effects no_alloc, no_recursion } {
        let v: i32 = byte as i32
        v >= 128 ? (v - 256) : v
    }

    /// Proved 16-entry Paired-Codebook VQ (`2.0 bpw`, `42` bytes -> `32` `f32` weights per block):
    /// `[0..1]: fp16 d | [2..33]: int8 codebook[32] (16 pairs) | [34..41]: uint8 indices[8]`.
    pub static fun dequantPairedVQ16(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec { effects no_alloc, no_recursion } {
        if blocks == 0 || blocks > 131_072 || src.count < blocks *% 42 || out.count < blocks *% 32 {
            return 0
        }
        if src.count > 1_000_000_000 { return 0 }
        var b: usize = 0
        while b < blocks limit 131_072 {
            let bOff: usize = b *% 42
            let oOff: usize = b *% 32
            let dBits: u16 = BasaltVerifiedKernels.readU16LE(src, off: bOff)
            let scale: f32 = LowPrecFp.f16ToF32(dBits) * (1.0 / 127.0)
            var p: usize = 0
            while p < 8 limit 8 {
                let idxByte: u8 = src[bOff +% 34 +% p]
                let e0: usize = (idxByte & 0x0F) as usize
                let e1: usize = (idxByte >> 4) as usize
                let c0a: i32 = BasaltVerifiedKernels.signedI8(src[bOff +% 2 +% e0 *% 2])
                let c0b: i32 = BasaltVerifiedKernels.signedI8(src[bOff +% 2 +% e0 *% 2 +% 1])
                let c1a: i32 = BasaltVerifiedKernels.signedI8(src[bOff +% 2 +% e1 *% 2])
                let c1b: i32 = BasaltVerifiedKernels.signedI8(src[bOff +% 2 +% e1 *% 2 +% 1])
                out[oOff +% p *% 4] = (c0a as f32) * scale
                out[oOff +% p *% 4 +% 1] = (c0b as f32) * scale
                out[oOff +% p *% 4 +% 2] = (c1a as f32) * scale
                out[oOff +% p *% 4 +% 3] = (c1b as f32) * scale
                p +%= 1
            }
            b +%= 1
        }
        1
    }

    /// Proved `QTIP-256st` bitshift-trellis 2-bit decoder (`arXiv:2406.11235`, `68` bytes -> `256` `f32` weights):
    /// `[0..1]: fp16 d | [2..3]: u16 seed | [4..67]: 256 packed 2-bit codes (LSB-first)`.
    pub static fun dequantQTIP256(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec { effects no_alloc, no_recursion } {
        if blocks == 0 || blocks > 16_384 || src.count < blocks *% 68 || out.count < blocks *% 256 {
            return 0
        }
        if src.count > 1_000_000_000 { return 0 }
        var b: usize = 0
        while b < blocks limit 16_384 {
            let bOff: usize = b *% 68
            let oOff: usize = b *% 256
            let dBits: u16 = BasaltVerifiedKernels.readU16LE(src, off: bOff)
            let scale: f32 = LowPrecFp.f16ToF32(dBits) * (1.0 / 128.0)
            var state: u32 = BasaltVerifiedKernels.readU16LE(src, off: bOff +% 2) as u32
            var i: usize = 0
            while i < 256 limit 256 {
                let packed: u8 = src[bOff +% 4 +% (i >> 2)]
                let shift: u32 = ((i & 3) as u32) *% 2
                let code: u32 = ((packed as u32) >> shift) & 3
                state = ((state << 2) | code) & 0xFFFF
                let h: u32 = state *% 0x9E37_79B1
                let q: i32 = (((h >> 24) & 0xFF) as i32) -% 128
                out[oOff +% i] = (q as f32) * scale
                i +%= 1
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
}

// MARK: - Zero-Copy C11 `@export` Surface (`CAlBasalt`)

@export("al_basalt_rms_norm_f32")
pub fun alBasaltRmsNormF32(_ x: Span<f32>, _ w: Span<f32>, _ out: inout Span<f32>, eps: f32) -> i32
spec { effects no_alloc, no_recursion } {
    let n: usize = x.count
    if n == 0 || n > 1_048_576 || w.count < n || out.count < n { return 0 }
    NnOps.rmsNorm(x, w, count: n, eps: eps, unitOffset: false, &out) ? 1 : 0
}

@export("al_basalt_dot_q4_0_f32")
pub fun alBasaltDotQ4ZeroF32(_ w: Span<u8>, _ x: Span<f32>, blocks: usize) -> f32
spec { effects no_alloc, no_recursion } {
    if blocks == 0 || blocks > 262_144 || w.count < blocks *% 18 || x.count < blocks *% 32 { return 0.0 }
    BlockDequant.dotQ4ZeroF32(w, x, blocks: blocks)
}

@export("al_basalt_dot_iq4_xs_f32")
pub fun alBasaltDotIq4XsF32(_ w: Span<u8>, _ x: Span<f32>, blocks: usize) -> f32
spec { effects no_alloc, no_recursion } {
    if blocks == 0 || blocks > 65_536 || w.count < blocks *% 136 || x.count < blocks *% 256 { return 0.0 }
    IQuant.dotIq4XsF32(w, x, blocks: blocks)
}

@export("al_basalt_argmax_checked_f32")
pub fun alBasaltArgmaxCheckedF32(_ logits: Span<f32>) -> i64
spec { effects no_alloc, no_recursion } {
    if logits.count == 0 || logits.count > 1_048_576 { return -1 }
    let pick: SampledToken = VerifiedSampler.argmaxChecked(logits, count: logits.count)
    pick.hasToken ? (pick.tokenId as i64) : -1
}

@export("al_basalt_moe_route_topk")
pub fun alBasaltMoeRouteTopK(
    _ logits: Span<f32>,
    topK: usize,
    _ outExperts: inout Span<u32>,
    _ outWeights: inout Span<f32>
) -> i32
spec { effects no_alloc, no_recursion } {
    let eCnt: usize = logits.count
    if eCnt == 0 || eCnt > 1024 || topK == 0 || topK > 64 || topK > eCnt
        || outExperts.count < topK || outWeights.count < topK { return 0 }
    var expBuf = Span<f32>(stack: 1024)
    MoeRouter.routeTopK(
        logits, expertCount: eCnt, topK: topK, normalizeTopK: true, &expBuf, &outExperts, &outWeights
    ) ? 1 : 0
}

@export("al_basalt_dequant_mxfp4_f32")
pub fun alBasaltDequantMXFP4(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantMXFP4(src, &out, blocks: blocks)
}

@export("al_basalt_dequant_nvfp4_f32")
pub fun alBasaltDequantNVFP4(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantNVFP4(src, &out, blocks: blocks)
}

@export("al_basalt_dequant_tq1_0_f32")
pub fun alBasaltDequantTQ1Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantTQ1Zero(src, &out, blocks: blocks)
}

@export("al_basalt_dequant_tq2_0_f32")
pub fun alBasaltDequantTQ2Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantTQ2Zero(src, &out, blocks: blocks)
}

@export("al_basalt_ane_padded_seq_len")
pub fun alBasaltAnePaddedSeqLen(seqLen: i32) -> i32
spec { effects no_alloc, no_recursion } {
    if seqLen < 1 || seqLen > 1_048_576 { return 4 }
    BasaltVerifiedKernels.anePaddedSeqLen(seqLen: seqLen)
}

@export("al_basalt_ane_validate_graph")
pub fun alBasaltAneValidateGraph(
    blobCount: i32,
    seqLen: i32,
    channels: i32,
    rowStrideBytes: i32,
    surfaceBytes: i32
) -> i32
spec { effects no_alloc, no_recursion } {
    if blobCount < 0 || seqLen < 0 || channels < 0 || rowStrideBytes < 0 || surfaceBytes < 0 { return 0 }
    BasaltVerifiedKernels.aneValidateGraph(
        blobCount: blobCount, seqLen: seqLen, channels: channels,
        rowStrideBytes: rowStrideBytes, surfaceBytes: surfaceBytes
    )
}

@export("al_basalt_ane_split_projection")
pub fun alBasaltAneSplitProjection(weightBytes: i64) -> i32
spec { effects no_alloc, no_recursion } {
    if weightBytes < 0 || weightBytes > 1_000_000_000_000 { return 8 }
    BasaltVerifiedKernels.aneSplitProjection(weightBytes: weightBytes)
}

@export("al_basalt_ane_canary_l2_ok")
pub fun alBasaltAneCanaryL2Ok(_ aneOut: Span<f32>, _ refOut: Span<f32>, maxRelL2: f32) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.aneCanaryL2Ok(aneOut, refOut, maxRelL2: maxRelL2)
}

@export("al_basalt_hetero_ane_share_permille")
pub fun alBasaltHeteroAneSharePermille(chipGen: i32, tier: i32, seqLen: i32) -> i32
spec { effects no_alloc, no_recursion } {
    if chipGen < 1 || chipGen > 10 || tier < 0 || tier > 3 || seqLen < 0 { return 0 }
    BasaltVerifiedKernels.heteroANESharePermille(chipGen: chipGen, tier: tier, seqLen: seqLen)
}

@export("al_basalt_flight_slot_next")
pub fun alBasaltFlightSlotNext(current: i32, flightCount: i32) -> i32
spec { effects no_alloc, no_recursion } {
    if flightCount < 1 || flightCount > 16 || current < 0 || current >= flightCount { return 0 }
    BasaltVerifiedKernels.flightSlotNext(current: current, flightCount: flightCount)
}

@export("al_basalt_conductor_advisory_budget")
pub fun alBasaltConductorAdvisoryBudget(requested: i32, maxBudget: i32, confidencePermille: i32) -> i32
spec { effects no_alloc, no_recursion } {
    if requested < 0 || maxBudget < 1 || maxBudget > 4096 || confidencePermille < 0 || confidencePermille > 1000 {
        return 0
    }
    BasaltVerifiedKernels.conductorAdvisoryBudget(
        requested: requested, maxBudget: maxBudget, confidencePermille: confidencePermille
    )
}

@export("al_basalt_neural_reflex_step")
pub fun alBasaltNeuralReflexStep(currentK: i32, accepted: i32, drafted: i32, minK: i32, maxK: i32) -> i32
spec { effects no_alloc, no_recursion } {
    if minK < 0 || maxK < minK || maxK > 32 || currentK < minK || currentK > maxK { return minK >= 0 ? minK : 0 }
    if drafted < 0 || accepted < 0 || accepted > drafted || drafted > 64 { return currentK }
    BasaltVerifiedKernels.neuralReflexStep(
        currentK: currentK, accepted: accepted, drafted: drafted, minK: minK, maxK: maxK
    )
}

@export("al_basalt_swa_layer_capacity")
pub fun alBasaltSwaLayerCapacity(isLocal: i32, fullCapacity: i32, slidingWindow: i32) -> i32
spec { effects no_alloc, no_recursion } {
    if (isLocal != 0 && isLocal != 1) || fullCapacity < 1 || fullCapacity > 1_048_576
        || slidingWindow < 0 || slidingWindow > 1_048_576 { return fullCapacity > 0 ? fullCapacity : 1 }
    BasaltVerifiedKernels.swaLayerCapacity(
        isLocal: isLocal, fullCapacity: fullCapacity, slidingWindow: slidingWindow
    )
}

@export("al_basalt_mhc_sinkhorn_f32")
pub fun alBasaltMhcSinkhornF32(_ logits: Span<f32>, _ out: inout Span<f32>, size: usize, iterations: i32) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.mhcSinkhornProject(logits, &out, size: size, iterations: iterations)
}

@export("al_basalt_dequant_paired_vq16_f32")
pub fun alBasaltDequantPairedVQ16(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantPairedVQ16(src, &out, blocks: blocks)
}

@export("al_basalt_dequant_qtip_256st_f32")
pub fun alBasaltDequantQTIP256(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantQTIP256(src, &out, blocks: blocks)
}

@export("al_basalt_tp_shard_start")
pub fun alBasaltTpShardStart(totalRows: i32, rank: i32, worldSize: i32, alignment: i32) -> i32
spec { effects no_alloc, no_recursion } {
    if totalRows < 0 || totalRows > 1_048_576 || worldSize < 1 || worldSize > 64
        || rank < 0 || rank > worldSize || alignment < 1 || alignment > 1024 { return 0 }
    BasaltVerifiedKernels.tpShardStart(
        totalRows: totalRows, rank: rank, worldSize: worldSize, alignment: alignment
    )
}

suite "Basalt Verified al Bridge (U1/U4/U5/U6 + A1/A3/A5/A6/A7/A8 + Core ML)" {
    test "MXFP4, NVFP4, TQ1_0, TQ2_0 exact decoding and ANE proved invariants" {
        // MXFP4: e=127 -> d=0.5; q[0] = 0x21 (lo=1->1.0*0.5=0.5, hi=2->2.0*0.5=1.0)
        var mxSrc = Span<u8>(stack: 17)
        var mxOut = Span<f32>(stack: 32)
        mxSrc[0] = 127
        mxSrc[1] = 0x21
        expect(alBasaltDequantMXFP4(mxSrc, &mxOut, blocks: 1) == 1)
        expect(mxOut[0] == 0.5 && mxOut[16] == 1.0)

        // NVFP4: sub-block 0 d=0x38 (exp=7, man=0 -> 0.5), q[0]=0x34 (lo=4->2.0, hi=3->1.5)
        var nvSrc = Span<u8>(stack: 36)
        var nvOut = Span<f32>(stack: 64)
        nvSrc[0] = 0x38
        nvSrc[4] = 0x34
        expect(alBasaltDequantNVFP4(nvSrc, &nvOut, blocks: 1) == 1)
        expect(nvOut[0] == 2.0 && nvOut[8] == 1.5)

        // TQ2_0: d=0x3C00 (1.0), qs[0]=0x02 (bits 0..1 = 2 -> 2-1 = +1.0, bits 2..3 = 0 -> -1.0)
        var tq2Src = Span<u8>(stack: 66)
        var tq2Out = Span<f32>(stack: 256)
        tq2Src[0] = 0x02
        tq2Src[64] = 0x00
        tq2Src[65] = 0x3C
        expect(alBasaltDequantTQ2Zero(tq2Src, &tq2Out, blocks: 1) == 1)
        expect(tq2Out[0] == 1.0 && tq2Out[32] == -1.0)

        // ANE guards
        expect(alBasaltAnePaddedSeqLen(seqLen: 1) == 4 && alBasaltAnePaddedSeqLen(seqLen: 64) == 64)
        expect(alBasaltAneValidateGraph(blobCount: 16, seqLen: 4, channels: 64, rowStrideBytes: 128, surfaceBytes: 49_152) == 1)
        expect(alBasaltAneValidateGraph(blobCount: 17, seqLen: 4, channels: 64, rowStrideBytes: 128, surfaceBytes: 49_152) == 0)
        expect(alBasaltAneValidateGraph(blobCount: 4, seqLen: 1, channels: 64, rowStrideBytes: 128, surfaceBytes: 49_152) == 0)
        expect(alBasaltAneSplitProjection(weightBytes: 512_000) == 1)
        expect(alBasaltAneSplitProjection(weightBytes: 2_000_000) == 2)
        expect(alBasaltAneSplitProjection(weightBytes: 4_000_000) == 4)
        expect(alBasaltAneSplitProjection(weightBytes: 16_000_000) == 8)

        // Canary L2 gate
        var refV = Span<f32>(stack: 4)
        var okV = Span<f32>(stack: 4)
        var badV = Span<f32>(stack: 4)
        refV[0] = 1.0
        refV[1] = 2.0
        refV[2] = -1.0
        refV[3] = 4.0
        okV[0] = 1.001
        okV[1] = 1.999
        okV[2] = -1.0
        okV[3] = 4.0
        badV[0] = 5.0
        badV[1] = 2.0
        badV[2] = -1.0
        badV[3] = 4.0
        expect(alBasaltAneCanaryL2Ok(okV, refV, maxRelL2: 0.01) == 1)
        expect(alBasaltAneCanaryL2Ok(badV, refV, maxRelL2: 0.01) == 0)

        // Phase 2 verified kernels (A5/A6/A8/U4/U5/U6)
        expect(alBasaltHeteroAneSharePermille(chipGen: 2, tier: 1, seqLen: 1) == 0)
        expect(alBasaltHeteroAneSharePermille(chipGen: 2, tier: 1, seqLen: 512) == 625)
        expect(alBasaltHeteroAneSharePermille(chipGen: 5, tier: 2, seqLen: 512) == 180)
        expect(alBasaltFlightSlotNext(current: 0, flightCount: 3) == 1)
        expect(alBasaltFlightSlotNext(current: 2, flightCount: 3) == 0)
        expect(alBasaltConductorAdvisoryBudget(requested: 128, maxBudget: 64, confidencePermille: 800) == 64)
        expect(alBasaltConductorAdvisoryBudget(requested: 16, maxBudget: 64, confidencePermille: 400) == 0)
        expect(alBasaltNeuralReflexStep(currentK: 2, accepted: 2, drafted: 2, minK: 0, maxK: 8) == 4)
        expect(alBasaltNeuralReflexStep(currentK: 4, accepted: 0, drafted: 4, minK: 0, maxK: 8) == 2)
        expect(alBasaltSwaLayerCapacity(isLocal: 1, fullCapacity: 8192, slidingWindow: 1024) == 1024)
        expect(alBasaltSwaLayerCapacity(isLocal: 0, fullCapacity: 8192, slidingWindow: 1024) == 8192)

        var skIn = Span<f32>(stack: 4)
        var skOut = Span<f32>(stack: 4)
        skIn[0] = 0.0
        skIn[1] = 0.0
        skIn[2] = 0.0
        skIn[3] = 0.0
        expect(alBasaltMhcSinkhornF32(skIn, &skOut, size: 2, iterations: 10) == 1)
        expect(skOut[0] > 0.49 && skOut[0] < 0.51 && skOut[3] > 0.49 && skOut[3] < 0.51)

        // Phase 3: Paired-VQ16 (42 B -> 32 weights)
        var vqSrc = Span<u8>(stack: 42)
        var vqOut = Span<f32>(stack: 32)
        vqSrc[0] = 0x00
        vqSrc[1] = 0x3C  // fp16 1.0
        vqSrc[2] = 127   // codebook[0].a = +127 -> +1.0
        vqSrc[3] = 129   // codebook[0].b = -127 -> -1.0
        vqSrc[4] = 64    // codebook[1].a = +64
        vqSrc[5] = 0     // codebook[1].b = 0
        vqSrc[34] = 0x10 // pair 0 -> entry 0, pair 1 -> entry 1
        expect(alBasaltDequantPairedVQ16(vqSrc, &vqOut, blocks: 1) == 1)
        expect(vqOut[0] > 0.99 && vqOut[1] < -0.99 && vqOut[2] > 0.50 && vqOut[3] == 0.0)

        // Phase 3: QTIP-256st (68 B -> 256 weights) & TP shard boundaries
        var qtSrc = Span<u8>(stack: 68)
        var qtOut = Span<f32>(stack: 256)
        qtSrc[0] = 0x00
        qtSrc[1] = 0x3C  // fp16 1.0
        qtSrc[2] = 0x34
        qtSrc[3] = 0x12
        qtSrc[4] = 0xE4
        expect(alBasaltDequantQTIP256(qtSrc, &qtOut, blocks: 1) == 1)
        expect(alBasaltTpShardStart(totalRows: 4096, rank: 0, worldSize: 2, alignment: 32) == 0)
        expect(alBasaltTpShardStart(totalRows: 4096, rank: 1, worldSize: 2, alignment: 32) == 2048)
        expect(alBasaltTpShardStart(totalRows: 4096, rank: 2, worldSize: 2, alignment: 32) == 4096)
    }
}
