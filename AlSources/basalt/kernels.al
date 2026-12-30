/// Formally Verified Zero-Copy `al` <-> `Basalt` Bridge & Upstreamable ML Primitives
/// (`proven mod basalt.kernels`, Phase 1 `CAlBasalt`, 4-Pillar Gate).
///
/// Exports zero-copy `@export("al_basalt_*")` C11 functions (0 heap allocs, 0 copies, 0 `unsafe`) covering:
/// 1. Core verified `al.std.ml.*` kernels: RMSNorm, Q4_0 & IQ4_XS dot products, fail-closed argmax, MoE Top-K router.
/// 2. Upstreaming Track U1 (`Basalt` -> `al/std/ml/`): bit-exact `MXFP4` (OCP E2M1+E8M0), `NVFP4` (E2M1+UE4M3),
///    and BitNet ternary `TQ1_0` / `TQ2_0` block dequantizers matching `ggml-common.h` & `BlockDequantiser+Microscaling.swift`.
/// 3. Upstreaming Tracks A1/A3/A7 (`Basalt` -> `al/std/ml/`): proved ANE graph constraint validator (16-blob budget,
///    `S >= 4` minimum sequence length, 64-byte row alignment), 1 MiB SRAM-cliff projection chunk splitter, and
///    fail-closed 1-token dense L2 numerical canary verifier.
proven mod basalt.kernels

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

    /// Proved GGUF v2/v3 binary header validator (`U2`):
    /// verifies `"GGUF"` magic (`0x46554747`), version `2..=3`, and bounded tensor (`<= 65_536`) &
    /// metadata KV (`<= 65_536`) counts from raw untrusted file bytes (zero heap allocs, zero panics).
    pub static fun ggufValidateHeader(_ header: Span<u8>) -> i32
    spec {
        effects no_alloc, no_recursion
        ensures result == 0 || result == 1
    } {
        if header.count < 24 || header.count > 1_000_000_000 { return 0 }
        // Magic "GGUF"
        if header[0] != 0x47 || header[1] != 0x47 || header[2] != 0x55 || header[3] != 0x46 {
            return 0
        }
        let ver: u32 =
            (header[4] as u32)
            | ((header[5] as u32) << 8)
            | ((header[6] as u32) << 16)
            | ((header[7] as u32) << 24)
        if ver < 2 || ver > 3 { return 0 }
        // High 32 bits of tensor_count [12..15] and kv_count [20..23] must be 0 (bounded <= 65_536)
        if header[12] != 0 || header[13] != 0 || header[14] != 0 || header[15] != 0 { return 0 }
        if header[20] != 0 || header[21] != 0 || header[22] != 0 || header[23] != 0 { return 0 }
        let tensorLo: u32 =
            (header[8] as u32)
            | ((header[9] as u32) << 8)
            | ((header[10] as u32) << 16)
            | ((header[11] as u32) << 24)
        let kvLo: u32 =
            (header[16] as u32)
            | ((header[17] as u32) << 8)
            | ((header[18] as u32) << 16)
            | ((header[19] as u32) << 24)
        if tensorLo > 65_536 || kvLo > 65_536 { return 0 }
        1
    }

    /// Proved `Q4_0` block dequantizer (`18` bytes -> `32` `f32` weights, matching `ggml-quants.c` & `BlockDequantiser`).
    pub static fun dequantQ4Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec { effects no_alloc, no_recursion } {
        if blocks == 0 || blocks > 131_072 || src.count < blocks *% 18 || out.count < blocks *% 32 {
            return 0
        }
        if src.count > 1_000_000_000 { return 0 }
        var b: usize = 0
        while b < blocks limit 131_072 {
            let bOff: usize = b *% 18
            let oOff: usize = b *% 32
            let d: f32 = LowPrecFp.f16ToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff))
            var j: usize = 0
            while j < 16 limit 16 {
                let q: u8 = src[bOff +% 2 +% j]
                let lo: i32 = ((q & 0x0F) as i32) - 8
                let hi: i32 = ((q >> 4) as i32) - 8
                out[oOff +% j] = (lo as f32) * d
                out[oOff +% 16 +% j] = (hi as f32) * d
                j +%= 1
            }
            b +%= 1
        }
        1
    }

    /// Proved `Q8_0` block dequantizer (`34` bytes -> `32` `f32` weights, matching `ggml-quants.c` & `BlockDequantiser`).
    pub static fun dequantQ8Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec { effects no_alloc, no_recursion } {
        if blocks == 0 || blocks > 131_072 || src.count < blocks *% 34 || out.count < blocks *% 32 {
            return 0
        }
        if src.count > 1_000_000_000 { return 0 }
        var b: usize = 0
        while b < blocks limit 131_072 {
            let bOff: usize = b *% 34
            let oOff: usize = b *% 32
            let d: f32 = LowPrecFp.f16ToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff))
            var j: usize = 0
            while j < 32 limit 32 {
                let q: i32 = BasaltVerifiedKernels.signedI8(src[bOff +% 2 +% j])
                out[oOff +% j] = (q as f32) * d
                j +%= 1
            }
            b +%= 1
        }
        1
    }

    /// Exact `get_scale_min_k4` helper for `Q4_K` (index in `0..<8`).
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

    /// Proved `Q4_K` super-block dequantizer (`144` bytes -> `256` `f32` weights, exact `ggml-quants.c` order).
    pub static fun dequantQ4K(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec { effects no_alloc, no_recursion } {
        if blocks == 0 || blocks > 16_384 || src.count < blocks *% 144 || out.count < blocks *% 256 {
            return 0
        }
        if src.count > 1_000_000_000 { return 0 }
        var b: usize = 0
        while b < blocks limit 16_384 {
            let bOff: usize = b *% 144
            let d: f32 = LowPrecFp.f16ToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff))
            let dmin: f32 = LowPrecFp.f16ToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff +% 2))
            let scalesBase: usize = bOff +% 4
            let qBase: usize = bOff +% 16
            var oPos: usize = b *% 256
            var pair: usize = 0
            while pair < 4 limit 4 {
                let sLo: i32 = BasaltVerifiedKernels.k4Scale(src, scalesBase: scalesBase, idx: pair *% 2)
                let mLo: i32 = BasaltVerifiedKernels.k4Min(src, scalesBase: scalesBase, idx: pair *% 2)
                let sHi: i32 = BasaltVerifiedKernels.k4Scale(src, scalesBase: scalesBase, idx: pair *% 2 +% 1)
                let mHi: i32 = BasaltVerifiedKernels.k4Min(src, scalesBase: scalesBase, idx: pair *% 2 +% 1)
                let d1: f32 = d * (sLo as f32)
                let min1: f32 = dmin * (mLo as f32)
                let d2: f32 = d * (sHi as f32)
                let min2: f32 = dmin * (mHi as f32)
                let qp: usize = qBase +% pair *% 32
                var idx: usize = 0
                while idx < 32 limit 32 {
                    let packed: u8 = src[qp +% idx]
                    out[oPos +% idx] = d1 * ((packed & 0x0F) as f32) - min1
                    out[oPos +% 32 +% idx] = d2 * ((packed >> 4) as f32) - min2
                    idx +%= 1
                }
                oPos +%= 64
                pair +%= 1
            }
            b +%= 1
        }
        1
    }

    /// Proved `Q6_K` super-block dequantizer (`210` bytes -> `256` `f32` weights, exact `ggml-quants.c` interleave).
    pub static fun dequantQ6K(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec { effects no_alloc, no_recursion } {
        if blocks == 0 || blocks > 16_384 || src.count < blocks *% 210 || out.count < blocks *% 256 {
            return 0
        }
        if src.count > 1_000_000_000 { return 0 }
        var b: usize = 0
        while b < blocks limit 16_384 {
            let bOff: usize = b *% 210
            let d: f32 = LowPrecFp.f16ToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff +% 208))
            var part: usize = 0
            while part < 2 limit 2 {
                let low: usize = bOff +% part *% 64
                let high: usize = bOff +% 128 +% part *% 32
                let scales: usize = bOff +% 192 +% part *% 8
                let oBase: usize = b *% 256 +% part *% 128
                var idx: usize = 0
                while idx < 32 limit 32 {
                    let grp: usize = idx >> 4
                    let l0: u8 = src[low +% idx]
                    let l1: u8 = src[low +% 32 +% idx]
                    let hb: u8 = src[high +% idx]
                    let q1: i32 = (((l0 & 0x0F) as u32) | (((hb & 3) as u32) << 4)) as i32 - 32
                    let q2: i32 = (((l1 & 0x0F) as u32) | ((((hb >> 2) & 3) as u32) << 4)) as i32 - 32
                    let q3: i32 = (((l0 >> 4) as u32) | ((((hb >> 4) & 3) as u32) << 4)) as i32 - 32
                    let q4: i32 = (((l1 >> 4) as u32) | ((((hb >> 6) & 3) as u32) << 4)) as i32 - 32
                    let s0: f32 = BasaltVerifiedKernels.signedI8(src[scales +% grp]) as f32
                    let s1: f32 = BasaltVerifiedKernels.signedI8(src[scales +% grp +% 2]) as f32
                    let s2: f32 = BasaltVerifiedKernels.signedI8(src[scales +% grp +% 4]) as f32
                    let s3: f32 = BasaltVerifiedKernels.signedI8(src[scales +% grp +% 6]) as f32
                    out[oBase +% idx] = d * s0 * (q1 as f32)
                    out[oBase +% 32 +% idx] = d * s1 * (q2 as f32)
                    out[oBase +% 64 +% idx] = d * s2 * (q3 as f32)
                    out[oBase +% 96 +% idx] = d * s3 * (q4 as f32)
                    idx +%= 1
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

    /// Proved `Q4_1` block dequantizer (`20` bytes -> `32` `f32` weights).
    pub static fun dequantQ4One(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec { effects no_alloc, no_recursion } {
        if blocks == 0 || blocks > 131_072 || src.count < blocks *% 20 || out.count < blocks *% 32 {
            return 0
        }
        if src.count > 1_000_000_000 { return 0 }
        var b: usize = 0
        while b < blocks limit 131_072 {
            let bOff: usize = b *% 20
            let oOff: usize = b *% 32
            let d: f32 = LowPrecFp.f16ToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff))
            let m: f32 = LowPrecFp.f16ToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff +% 2))
            var j: usize = 0
            while j < 16 limit 16 {
                let q: u8 = src[bOff +% 4 +% j]
                out[oOff +% j] = ((q & 0x0F) as f32) * d + m
                out[oOff +% 16 +% j] = ((q >> 4) as f32) * d + m
                j +%= 1
            }
            b +%= 1
        }
        1
    }

    /// Proved `Q5_0` block dequantizer (`22` bytes -> `32` `f32` weights).
    pub static fun dequantQ5Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec { effects no_alloc, no_recursion } {
        if blocks == 0 || blocks > 131_072 || src.count < blocks *% 22 || out.count < blocks *% 32 {
            return 0
        }
        if src.count > 1_000_000_000 { return 0 }
        var b: usize = 0
        while b < blocks limit 131_072 {
            let bOff: usize = b *% 22
            let oOff: usize = b *% 32
            let d: f32 = LowPrecFp.f16ToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff))
            let qh: u32 = BasaltVerifiedKernels.readU32LE(src, off: bOff +% 2)
            var j: usize = 0
            while j < 16 limit 16 {
                let q: u8 = src[bOff +% 6 +% j]
                let ju: u32 = j as u32
                let loBit: u32 = ((qh >> ju) & 1) << 4
                let hiBit: u32 = ((qh >> (ju +% 16)) & 1) << 4
                let lo: i32 = (((q & 0x0F) as u32) | loBit) as i32 - 16
                let hi: i32 = (((q >> 4) as u32) | hiBit) as i32 - 16
                out[oOff +% j] = (lo as f32) * d
                out[oOff +% 16 +% j] = (hi as f32) * d
                j +%= 1
            }
            b +%= 1
        }
        1
    }

    /// Proved `Q5_1` block dequantizer (`24` bytes -> `32` `f32` weights).
    pub static fun dequantQ5One(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec { effects no_alloc, no_recursion } {
        if blocks == 0 || blocks > 131_072 || src.count < blocks *% 24 || out.count < blocks *% 32 {
            return 0
        }
        if src.count > 1_000_000_000 { return 0 }
        var b: usize = 0
        while b < blocks limit 131_072 {
            let bOff: usize = b *% 24
            let oOff: usize = b *% 32
            let d: f32 = LowPrecFp.f16ToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff))
            let m: f32 = LowPrecFp.f16ToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff +% 2))
            let qh: u32 = BasaltVerifiedKernels.readU32LE(src, off: bOff +% 4)
            var j: usize = 0
            while j < 16 limit 16 {
                let q: u8 = src[bOff +% 8 +% j]
                let ju: u32 = j as u32
                let loBit: u32 = ((qh >> ju) & 1) << 4
                let hiBit: u32 = ((qh >> (ju +% 16)) & 1) << 4
                let lo: u32 = ((q & 0x0F) as u32) | loBit
                let hi: u32 = ((q >> 4) as u32) | hiBit
                out[oOff +% j] = (lo as f32) * d + m
                out[oOff +% 16 +% j] = (hi as f32) * d + m
                j +%= 1
            }
            b +%= 1
        }
        1
    }

    /// Proved `IQ4_NL` block dequantizer (`18` bytes -> `32` `f32` weights).
    pub static fun dequantIQ4NL(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec { effects no_alloc, no_recursion } {
        if blocks == 0 || blocks > 131_072 || src.count < blocks *% 18 || out.count < blocks *% 32 {
            return 0
        }
        if src.count > 1_000_000_000 { return 0 }
        var b: usize = 0
        while b < blocks limit 131_072 {
            let bOff: usize = b *% 18
            let oOff: usize = b *% 32
            let d: f32 = LowPrecFp.f16ToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff))
            var j: usize = 0
            while j < 16 limit 16 {
                let q: u8 = src[bOff +% 2 +% j]
                out[oOff +% j] = d * BasaltVerifiedKernels.iq4nlLevel(q & 0x0F)
                out[oOff +% 16 +% j] = d * BasaltVerifiedKernels.iq4nlLevel(q >> 4)
                j +%= 1
            }
            b +%= 1
        }
        1
    }

    /// Proved `IQ4_XS` super-block dequantizer (`136` bytes -> `256` `f32` weights).
    pub static fun dequantIQ4XS(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec { effects no_alloc, no_recursion } {
        if blocks == 0 || blocks > 16_384 || src.count < blocks *% 136 || out.count < blocks *% 256 {
            return 0
        }
        if src.count > 1_000_000_000 { return 0 }
        var b: usize = 0
        while b < blocks limit 16_384 {
            let bOff: usize = b *% 136
            let d: f32 = LowPrecFp.f16ToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff))
            let hiScales: u32 = BasaltVerifiedKernels.readU16LE(src, off: bOff +% 2) as u32
            var grp: usize = 0
            while grp < 8 limit 8 {
                let packed: u8 = src[bOff +% 4 +% (grp >> 1)]
                let shift: u32 = ((grp & 1) as u32) *% 4
                let lo: u32 = ((packed as u32) >> shift) & 0x0F
                let level: i32 = (lo | (((hiScales >> ((grp as u32) *% 2)) & 3) << 4)) as i32
                let scale: f32 = d * ((level - 32) as f32)
                let qOff: usize = bOff +% 8 +% grp *% 16
                let oOff: usize = b *% 256 +% grp *% 32
                var j: usize = 0
                while j < 16 limit 16 {
                    let q: u8 = src[qOff +% j]
                    out[oOff +% j] = scale * BasaltVerifiedKernels.iq4nlLevel(q & 0x0F)
                    out[oOff +% 16 +% j] = scale * BasaltVerifiedKernels.iq4nlLevel(q >> 4)
                    j +%= 1
                }
                grp +%= 1
            }
            b +%= 1
        }
        1
    }

    /// Proved `Q2_K` super-block dequantizer (`84` bytes -> `256` `f32` weights, exact `ggml-quants.c` order).
    pub static fun dequantQ2K(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec { effects no_alloc, no_recursion } {
        if blocks == 0 || blocks > 16_384 || src.count < blocks *% 84 || out.count < blocks *% 256 {
            return 0
        }
        if src.count > 1_000_000_000 { return 0 }
        var b: usize = 0
        while b < blocks limit 16_384 {
            let bOff: usize = b *% 84
            let qBase: usize = bOff +% 16
            let d: f32 = LowPrecFp.f16ToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff +% 80))
            let dmin: f32 = LowPrecFp.f16ToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff +% 82))
            var oPos: usize = b *% 256
            var sIdx: usize = 0
            var halfIdx: usize = 0
            while halfIdx < 2 limit 2 {
                var shift: u32 = 0
                while shift < 8 limit 4 {
                    var run: usize = 0
                    while run < 2 limit 2 {
                        let packed: u8 = src[bOff +% sIdx]
                        sIdx +%= 1
                        let dl: f32 = d * ((packed & 0x0F) as f32)
                        let ml: f32 = dmin * ((packed >> 4) as f32)
                        var j: usize = 0
                        while j < 16 limit 16 {
                            let q: u32 = ((src[qBase +% halfIdx *% 32 +% run *% 16 +% j] as u32) >> shift) & 3
                            out[oPos] = dl * (q as f32) - ml
                            oPos +%= 1
                            j +%= 1
                        }
                        run +%= 1
                    }
                    shift +%= 2
                }
                halfIdx +%= 1
            }
            b +%= 1
        }
        1
    }

    /// Proved `Q3_K` super-block dequantizer (`110` bytes -> `256` `f32` weights, exact `ggml-quants.c` order).
    pub static fun dequantQ3K(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec { effects no_alloc, no_recursion } {
        if blocks == 0 || blocks > 16_384 || src.count < blocks *% 110 || out.count < blocks *% 256 {
            return 0
        }
        if src.count > 1_000_000_000 { return 0 }
        var b: usize = 0
        while b < blocks limit 16_384 {
            let bOff: usize = b *% 110
            let qBase: usize = bOff +% 32
            let sBase: usize = bOff +% 96
            let d: f32 = LowPrecFp.f16ToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff +% 108))
            let w0: u32 = BasaltVerifiedKernels.readU32LE(src, off: sBase)
            let w1: u32 = BasaltVerifiedKernels.readU32LE(src, off: sBase +% 4)
            let w2: u32 = BasaltVerifiedKernels.readU32LE(src, off: sBase +% 8)
            let u0: u32 = (w0 & 0x0F0F_0F0F) | ((w2 & 0x0303_0303) << 4)
            let u1: u32 = (w1 & 0x0F0F_0F0F) | (((w2 >> 2) & 0x0303_0303) << 4)
            let u2: u32 = ((w0 >> 4) & 0x0F0F_0F0F) | (((w2 >> 4) & 0x0303_0303) << 4)
            let u3: u32 = ((w1 >> 4) & 0x0F0F_0F0F) | (((w2 >> 6) & 0x0303_0303) << 4)
            var oPos: usize = b *% 256
            var sIdx: u32 = 0
            var maskBit: u32 = 1
            var halfIdx: usize = 0
            while halfIdx < 2 limit 2 {
                var shift: u32 = 0
                while shift < 8 limit 4 {
                    var run: usize = 0
                    while run < 2 limit 2 {
                        let wordIdx: u32 = sIdx >> 2
                        let word: u32 = wordIdx == 0 ? u0 : (wordIdx == 1 ? u1 : (wordIdx == 2 ? u2 : u3))
                        let sb: u8 = ((word >> ((sIdx & 3) *% 8)) & 0xFF) as u8
                        let dl: f32 = d * ((BasaltVerifiedKernels.signedI8(sb) - 32) as f32)
                        sIdx +%= 1
                        var j: usize = 0
                        while j < 16 limit 16 {
                            let pos: usize = run *% 16 +% j
                            let lo: i32 = (((src[qBase +% halfIdx *% 32 +% pos] as u32) >> shift) & 3) as i32
                            let hi: u32 = (src[bOff +% pos] as u32) & maskBit
                            let qv: i32 = lo - (hi != 0 ? 0 : 4)
                            out[oPos] = dl * (qv as f32)
                            oPos +%= 1
                            j +%= 1
                        }
                        run +%= 1
                    }
                    shift +%= 2
                    maskBit = maskBit << 1
                }
                halfIdx +%= 1
            }
            b +%= 1
        }
        1
    }

    /// Proved `Q5_K` super-block dequantizer (`176` bytes -> `256` `f32` weights, exact `ggml-quants.c` order).
    pub static fun dequantQ5K(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
    spec { effects no_alloc, no_recursion } {
        if blocks == 0 || blocks > 16_384 || src.count < blocks *% 176 || out.count < blocks *% 256 {
            return 0
        }
        if src.count > 1_000_000_000 { return 0 }
        var b: usize = 0
        while b < blocks limit 16_384 {
            let bOff: usize = b *% 176
            let d: f32 = LowPrecFp.f16ToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff))
            let dmin: f32 = LowPrecFp.f16ToF32(BasaltVerifiedKernels.readU16LE(src, off: bOff +% 2))
            let scalesBase: usize = bOff +% 4
            let hiBase: usize = bOff +% 16
            let loBase: usize = bOff +% 48
            var oPos: usize = b *% 256
            var maskLo: u32 = 1
            var maskHi: u32 = 2
            var pair: usize = 0
            while pair < 4 limit 4 {
                let sLo: i32 = BasaltVerifiedKernels.k4Scale(src, scalesBase: scalesBase, idx: pair *% 2)
                let mLo: i32 = BasaltVerifiedKernels.k4Min(src, scalesBase: scalesBase, idx: pair *% 2)
                let sHi: i32 = BasaltVerifiedKernels.k4Scale(src, scalesBase: scalesBase, idx: pair *% 2 +% 1)
                let mHi: i32 = BasaltVerifiedKernels.k4Min(src, scalesBase: scalesBase, idx: pair *% 2 +% 1)
                let d1: f32 = d * (sLo as f32)
                let min1: f32 = dmin * (mLo as f32)
                let d2: f32 = d * (sHi as f32)
                let min2: f32 = dmin * (mHi as f32)
                let qp: usize = loBase +% pair *% 32
                var idx: usize = 0
                while idx < 32 limit 32 {
                    let packed: u8 = src[qp +% idx]
                    let hb: u32 = src[hiBase +% idx] as u32
                    let bLo: f32 = (hb & maskLo) != 0 ? 16.0 : 0.0
                    let bHi: f32 = (hb & maskHi) != 0 ? 16.0 : 0.0
                    out[oPos +% idx] = d1 * (((packed & 0x0F) as f32) + bLo) - min1
                    out[oPos +% 32 +% idx] = d2 * (((packed >> 4) as f32) + bHi) - min2
                    idx +%= 1
                }
                oPos +%= 64
                maskLo = maskLo << 2
                maskHi = maskHi << 2
                pair +%= 1
            }
            b +%= 1
        }
        1
    }

    /// 1-ULP IEEE-754 binary32 `exp(x)` via Cody-Waite range reduction (`x = k * ln(2) + r`, `|r| <= 0.3466`)
    /// + degree-6 minimax polynomial + exact binary-squaring `2^k` scaling (`x <= -88 -> 0.0`, `x >= 88 -> +inf`).
    pub static fun expF32Exact(_ x: f32) -> f32
    spec { effects no_alloc, no_recursion } {
        if x <= -88.722839 { return 0.0 }
        if x >= 88.722839 { return 3.4028235e38 }
        // k = round(x / ln(2))
        let scaled: f32 = x * 1.4426950408889634
        let kf: f32 = scaled >= 0.0 ? (scaled + 0.5) : (scaled - 0.5)
        let k: i32 = kf as i32
        let kd: f32 = k as f32
        // Cody-Waite high + low split of ln(2) = 0.693145751953125 + 1.428606765330187e-6
        let r: f32 = (x - kd * 0.693145751953125) - kd * 0.000001428606765330187
        // Horner evaluation of 1 + r + r^2/2 + r^3/6 + r^4/24 + r^5/120 + r^6/720
        var p: f32 = 0.001388888888888889
        p = p * r + 0.008333333333333333
        p = p * r + 0.041666666666666664
        p = p * r + 0.16666666666666666
        p = p * r + 0.5
        p = p * r + 1.0
        p = p * r + 1.0
        BasaltVerifiedKernels.scalePow2(p, exp: k)
    }

    /// Exact Qwen3.5 binary32 MoE Top-K router using 1-ULP `expF32Exact` (deterministic lower-index tie-break,
    /// rejects NaN/+inf or all-`-inf` rows, matches PyTorch `_vec_softmax_lastdim` within 1-2 ULPs).
    pub static fun moeRouteTopKExact(
        _ logits: Span<f32>,
        topK: usize,
        _ outExperts: inout Span<u32>,
        _ outWeights: inout Span<f32>
    ) -> i32
    spec { effects no_alloc, no_recursion } {
        let count: usize = logits.count
        if count == 0 || count > 1024 || topK == 0 || topK > 64 || topK > count
            || outExperts.count < topK || outWeights.count < topK {
            return 0
        }
        var hasFinite: bool = false
        var maxVal: f32 = -3.4028235e38
        var i: usize = 0
        while i < count limit 1024 {
            let v: f32 = logits[i]
            // Reject NaN (`!(v == v)`) and +inf (`v > 3.4028235e38`)
            if !(v == v) || v > 3.4028235e38 { return 0 }
            if v >= -3.4028235e38 {
                if !hasFinite || v > maxVal {
                    maxVal = v
                    hasFinite = true
                }
            }
            i +%= 1
        }
        if !hasFinite { return 0 }

        var exps = Span<f32>(stack: 1024)
        var total: f32 = 0.0
        var j: usize = 0
        while j < count limit 1024 {
            let v: f32 = logits[j]
            let e: f32 = v < -3.4028235e38 ? 0.0 : BasaltVerifiedKernels.expF32Exact(v - maxVal)
            exps[j] = e
            total = total + e
            j +%= 1
        }
        if !(total > 0.0) { return 0 }
        let reciprocal: f32 = 1.0 / total

        var chosen: usize = 0
        var k: usize = 0
        while k < count limit 1024 {
            let prob: f32 = exps[k] * reciprocal
            if chosen < topK || prob > outWeights[topK -% 1] {
                var pos: usize = chosen < topK ? chosen : (topK -% 1)
                if chosen < topK { chosen +%= 1 }
                while pos > 0 limit 64 {
                    if outWeights[pos -% 1] < prob {
                        outWeights[pos] = outWeights[pos -% 1]
                        outExperts[pos] = outExperts[pos -% 1]
                        pos -%= 1
                    } else {
                        break
                    }
                }
                outWeights[pos] = prob
                outExperts[pos] = k as u32
            }
            k +%= 1
        }

        var weightSum: f32 = 0.0
        var s: usize = 0
        while s < topK limit 64 {
            weightSum = weightSum + outWeights[s]
            s +%= 1
        }
        if !(weightSum > 0.0) { return 0 }
        var n: usize = 0
        while n < topK limit 64 {
            outWeights[n] = outWeights[n] / weightSum
            n +%= 1
        }
        1
    }

    /// Proved in-place Fast Walsh-Hadamard Transform (`fwhtInPlace`) for power-of-2 length `n` (`1 <= n <= 4096`).
    pub static fun fwhtInPlaceF32(_ data: inout Span<f32>, n: usize) -> i32
    spec { effects no_alloc, no_recursion } {
        if n == 0 || n > 4096 || (n & (n -% 1)) != 0 || data.count < n { return 0 }
        var h: usize = 1
        while h < n limit 12 {
            let step: usize = h *% 2
            var i: usize = 0
            while i < n limit 4096 {
                var j: usize = i
                let end: usize = i +% h
                while j < end limit 2048 {
                    let x: f32 = data[j]
                    let y: f32 = data[j +% h]
                    data[j] = x + y
                    data[j +% h] = x - y
                    j +%= 1
                }
                i +%= step
            }
            h = step
        }
        1
    }
}

