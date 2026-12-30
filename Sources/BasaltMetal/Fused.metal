// Fusing pays only inside one command buffer: 211 kernels back-to-back in one commit measured 0.47ms vs 25.9ms as 211 separate round trips.
// Every kernel here reads and writes fp32 activations (matching the GEMV kernels beside them), so values pass between them with no conversion.
#include <metal_stdlib>
#include "Activation.h"
#include "Normalisation.h"
#include "Rotary.h"
using namespace metal;

/// 256 threads/8 simdgroups is load-bearing (the reduction kernels below carve threadgroup memory by simdgroup), not an occupancy knob -- spelled through `Normalisation.h`'s `RMS_THREADS`/`RMS_SIMDGROUPS` so a normalising GEMV can't drift from this width.
#define FUSED_THREADS RMS_THREADS
#define FUSED_SIMDGROUPS RMS_SIMDGROUPS

struct NormParams {
    uint rowLength;
    uint rowCount;
    uint hasGain;
    float epsilon;
};

struct RopeParams {
    uint headDimension;
    uint headCount;
    uint tokenCount;
    uint interleaved;
    uint tableOffset;
};

struct ElementwiseParams {
    uint count;
    uint mode;
    uint rowLength;
};

/// epsilon is inside the sqrt (matching every implementation this engine must agree with); outside, it shifts the result ~0.5% -- enough to change a logit ranking.
/// The sum is reassociated across 256 lanes rather than left-to-right: the one deliberate numerical departure from the reference, checked by unchanged greedy output over a whole model.
/// `_half` isn't a precision choice: a tiled GEMM stages its activation as `half` regardless, so writing two bytes here is byte-identical to writing four and letting the GEMM round it (same fp32 value, same conversion).
#define RMS_NORM(name, out)                                                       \
    kernel void name(                                                             \
        device const float *x [[buffer(0)]],                                      \
        device const float *gain [[buffer(1)]],                                   \
        device out *y [[buffer(2)]],                                              \
        constant NormParams &p [[buffer(3)]],                                     \
        uint row [[threadgroup_position_in_grid]],                                \
        uint tid [[thread_index_in_threadgroup]],                                 \
        uint lane [[thread_index_in_simdgroup]],                                  \
        uint sg [[simdgroup_index_in_threadgroup]]) {                             \
        if (row >= p.rowCount) { return; }                                        \
        threadgroup float partial[FUSED_SIMDGROUPS];                              \
        device const float *source = x + (ulong)row * p.rowLength;                \
        device out *destination = y + (ulong)row * p.rowLength;                   \
                                                                                  \
        const float total = rms_total(                                            \
            rms_sum(source, p.rowLength, tid), lane, sg, partial);                \
        const float scale = rms_scale(total, p.rowLength, p.epsilon);             \
        for (uint i = tid; i < p.rowLength; i += FUSED_THREADS) {                 \
            destination[i] = (out)rms_apply(                                      \
                source[i], scale, p.hasGain != 0 ? gain[i] : 1.0f);               \
        }                                                                         \
    }

RMS_NORM(rms_norm, float)
RMS_NORM(rms_norm_half, half)

/// Per-row RMSNorm followed by `silu(gate) * normed` in one launch — the tail of every GatedDeltaNet block
/// (`rmsnorm(o) · gain · silu(z)`). Uses the exact same `rms_*` and `silu_of` definitions as `rms_norm` and
/// `elementwise` case 6 so output is bit-for-bit identical; `_half` narrows directly for prefill tiled GEMMs.
#define RMS_NORM_SILU_GATED(name, out)                                            \
    kernel void name(                                                             \
        device const float *x [[buffer(0)]],                                      \
        device const float *gain [[buffer(1)]],                                   \
        device out *y [[buffer(2)]],                                              \
        constant NormParams &p [[buffer(3)]],                                     \
        device const float *gate [[buffer(4)]],                                   \
        uint row [[threadgroup_position_in_grid]],                                \
        uint tid [[thread_index_in_threadgroup]],                                 \
        uint lane [[thread_index_in_simdgroup]],                                  \
        uint sg [[simdgroup_index_in_threadgroup]]) {                             \
        if (row >= p.rowCount) { return; }                                        \
        threadgroup float partial[FUSED_SIMDGROUPS];                              \
        const ulong base = (ulong)row * p.rowLength;                              \
        device const float *source = x + base;                                    \
        device const float *g = gate + base;                                      \
        device out *destination = y + base;                                       \
                                                                                  \
        const float total = rms_total(                                            \
            rms_sum(source, p.rowLength, tid), lane, sg, partial);                \
        const float scale = rms_scale(total, p.rowLength, p.epsilon);             \
        for (uint i = tid; i < p.rowLength; i += FUSED_THREADS) {                 \
            const float normed = rms_apply(                                       \
                source[i], scale, p.hasGain != 0 ? gain[i] : 1.0f);               \
            destination[i] = (out)(silu_of(g[i]) * normed);                       \
        }                                                                         \
    }

RMS_NORM_SILU_GATED(rms_norm_silu_gated, float)
RMS_NORM_SILU_GATED(rms_norm_silu_gated_half, half)

/// Per-row RMSNorm followed by elementwise addition `rms_norm(x, gain) + other` in one launch — matches
/// Gemma 2/3/4 post-norm residuals (`x + post_norm(attn_out)`, `x + post_norm(ffn_out)`, `x + post_norm(ple_proj)`)
/// and Gemma 4 PLE token combination (`rms_norm(ple.projected, gain) + ple.tok`). Bit-for-bit identical to
/// `rms_norm` followed by `elementwise` add while eliminating the intermediate buffer and barrier.
kernel void rms_norm_add(
    device const float *x [[buffer(0)]],
    device const float *gain [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant NormParams &p [[buffer(3)]],
    device const float *other [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rowCount) { return; }
    threadgroup float partial[FUSED_SIMDGROUPS];
    const ulong base = (ulong)row * p.rowLength;
    device const float *source = x + base;
    device const float *rhs = other + base;
    device float *destination = y + base;

    const float total = rms_total(
        rms_sum(source, p.rowLength, tid), lane, sg, partial);
    const float scale = rms_scale(total, p.rowLength, p.epsilon);
    for (uint i = tid; i < p.rowLength; i += FUSED_THREADS) {
        const float normed = rms_apply(
            source[i], scale, p.hasGain != 0 ? gain[i] : 1.0f);
        destination[i] = normed + rhs[i];
    }
}

/// `sum_out` is stored, not just used internally: the residual stream feeds both the next sub-block's normalisation and the addition after it, so the sum is a value the region needs, not disposable.
/// Bit-identical to the unfused pair (same fp32 add, same fma-chain reduction order, no extra rounding), so it needs no tolerance argument in tests.
/// No barrier between the two loops: each thread re-reads `sum_out` only at the indices it wrote itself. And `sum_out` itself never narrows (stays fp32 in both twins) since nothing that reads it would round it.
#define RMS_NORM_RESIDUAL(name, out)                                              \
    kernel void name(                                                             \
        device const float *a [[buffer(0)]],                                      \
        device const float *gain [[buffer(1)]],                                   \
        device out *y [[buffer(2)]],                                              \
        constant NormParams &p [[buffer(3)]],                                     \
        device const float *b [[buffer(4)]],                                      \
        device float *sum_out [[buffer(5)]],                                      \
        uint row [[threadgroup_position_in_grid]],                                \
        uint tid [[thread_index_in_threadgroup]],                                 \
        uint lane [[thread_index_in_simdgroup]],                                  \
        uint sg [[simdgroup_index_in_threadgroup]]) {                             \
        if (row >= p.rowCount) { return; }                                        \
        threadgroup float partial[FUSED_SIMDGROUPS];                              \
        const ulong base = (ulong)row * p.rowLength;                              \
        device const float *left = a + base;                                      \
        device const float *right = b + base;                                     \
        device float *added = sum_out + base;                                     \
        device out *destination = y + base;                                       \
                                                                                  \
        float sum = 0.0f;                                                         \
        for (uint i = tid; i < p.rowLength; i += FUSED_THREADS) {                 \
            const float value = left[i] + right[i];                               \
            added[i] = value;                                                     \
            sum = fma(value, value, sum);                                         \
        }                                                                         \
        const float total = rms_total(sum, lane, sg, partial);                    \
        const float scale = rms_scale(total, p.rowLength, p.epsilon);             \
        for (uint i = tid; i < p.rowLength; i += FUSED_THREADS) {                 \
            destination[i] = (out)rms_apply(                                      \
                left[i] + right[i], scale, p.hasGain != 0 ? gain[i] : 1.0f);      \
        }                                                                         \
    }

RMS_NORM_RESIDUAL(rms_norm_residual, float)
RMS_NORM_RESIDUAL(rms_norm_residual_half, half)

/// Never evaluates cos/sin or derives a frequency series: angles come entirely from host-precomputed tables (the same `cosf`/`sinf` the reference uses), so rotation here is bit-for-bit what the per-operation path produces.
kernel void rope_apply(
    device const float *x [[buffer(0)]],
    device const float *cosine [[buffer(1)]],
    device const float *sine [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant RopeParams &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    const uint halfWidth = p.headDimension / 2;
    if (halfWidth == 0 || gid >= p.tokenCount * p.headCount * halfWidth) { return; }
    const uint pair = gid % halfWidth;
    const uint rest = gid / halfWidth;
    const uint head = rest % p.headCount;
    const uint token = rest / p.headCount;
    const uint base = (token * p.headCount + head) * p.headDimension;
    // tableOffset: 0 for a standalone region; `k * width` for step k of a chained decode, whose N table sets are staged end to end since the host can't rewrite a buffer mid-command-buffer.
    const uint table = p.tableOffset + base;
    const bool interleaved = p.interleaved != 0;
    const RotaryPair pairing =
        rotary_pair(interleaved ? 2 * pair : pair, p.headDimension, interleaved);
    const float2 turned = rotate_pair(
        x[base + pairing.first], x[base + pairing.second],
        cosine[table + pairing.angle], sine[table + pairing.angle]);
    y[base + pairing.first] = turned.x;
    y[base + pairing.second] = turned.y;
}

/// `rowLength` is an unconditional modulus, not a branch: at a decode step `rowLength == count` so it's the identity, but a branch taken always at 500 tokens and never at one costs the warp either way -- the `%` costs one ALU op regardless.
kernel void elementwise(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant ElementwiseParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) { return; }
    const float x = a[gid];
    const uint j = gid % p.rowLength;
    switch (p.mode) {
    case 0: y[gid] = x + b[j]; break;
    case 1: y[gid] = x * b[j]; break;
    case 2: y[gid] = x - b[j]; break;
    case 3: y[gid] = silu_of(x); break;
    case 4: y[gid] = gelu_of(x); break;
    // Mode 6 must agree to the bit with the tiled GEMM's gated epilogue (a folded projection writes what this kernel would have written): both spell `silu_of(·) * ·` against the one definition in `Activation.h`, compiled in rather than selected since a selection the compiler can't fold contracts differently.
    case 6: y[gid] = silu_of(x) * b[j]; break;
    case 7: y[gid] = gelu_of(x) * b[j]; break;
    case 8: y[gid] = sigmoid_of(x); break;
    case 9: y[gid] = sigmoid_of(x) * b[j]; break;
    case 10: y[gid] = gelu_tanh_of(x); break;
    case 11: y[gid] = gelu_tanh_of(x) * b[j]; break;
    case 12: y[gid] = x * b[gid / p.rowLength]; break;
    default: y[gid] = x; break;
    }
}

/// Fused `silu(gate) * up -> half` written directly into the narrowed FP16 intermediate buffer for `ffn_down`.
kernel void silu_mul_f32_to_f16(
    device const float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    device half *y [[buffer(2)]],
    constant ElementwiseParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) { return; }
    y[gid] = half(silu_of(gate[gid]) * up[gid]);
}

/// Fast `float -> half` conversion for transient MPS prefill activations when the source is kept in FP32.
kernel void cast_f32_to_f16(
    device const float *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant ElementwiseParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) { return; }
    dst[gid] = half(src[gid]);
}
