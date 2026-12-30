// Avoids a host round trip per token: commit-to-GPU-start + GPU-end-to-wake measured ~460us, paid once per token because the host is normally in the loop (submit, wait, argmax, gather, resubmit).
// A row with no maximum (all-NaN or all -inf) answers 0: the sentinel survives every thread's reduction untouched, matching what `SamplingPolicy.argmax(_:)` does for a diverged model.

#include <metal_stdlib>

#include "QuantisedDecoders.h"

using namespace metal;

// Must be a power of two: the tree reduction below halves the stride each round.
#define ARGMAX_THREADS 256

/// The sentinel for "this lane never saw anything above -infinity".
#define ARGMAX_NONE 0xFFFFFFFFu

struct ArgmaxParams {
    uint count;
    /// Which entry of the token buffer this step's answer is written to.
    uint slot;
    uint forbiddenCount;
};

inline bool argmax_forbidden(uint index, device const uint *forbidden, uint count) {
    for (uint slot = 0; slot < count; ++slot) {
        if (forbidden[slot] == index) { return true; }
    }
    return false;
}

/// One threadgroup regardless of vocabulary size: the row is memory-bound (192 KB), so splitting across threadgroups would need a second dispatch to combine them, costing more than the barrier saves.
kernel void argmax_f32(
    device const float *logits [[buffer(0)]],
    device uint *tokens [[buffer(1)]],
    constant ArgmaxParams &p [[buffer(2)]],
    device const uint *forbidden [[buffer(3)]],
    uint lane [[thread_position_in_threadgroup]],
    uint width [[threads_per_threadgroup]]) {
    threadgroup float values[ARGMAX_THREADS];
    threadgroup uint indices[ARGMAX_THREADS];

    float best = -INFINITY;
    uint at = ARGMAX_NONE;
    if (p.forbiddenCount == 0u) {
        const uint vecCount = p.count >> 2u;
        device const float4 *logits4 = (device const float4 *)logits;
        for (uint v = lane; v < vecCount; v += width) {
            const float4 vals = logits4[v];
            const uint base = v << 2u;
            if (vals.x > best) { best = vals.x; at = base; }
            if (vals.y > best) { best = vals.y; at = base + 1u; }
            if (vals.z > best) { best = vals.z; at = base + 2u; }
            if (vals.w > best) { best = vals.w; at = base + 3u; }
        }
        for (uint index = (vecCount << 2u) + lane; index < p.count; index += width) {
            const float value = logits[index];
            if (value > best) { best = value; at = index; }
        }
    } else {
        for (uint index = lane; index < p.count; index += width) {
            if (argmax_forbidden(index, forbidden, p.forbiddenCount)) { continue; }
            const float value = logits[index];
            // Strictly greater: a lane keeps the earliest index at its own max. `>` is false against NaN, so a NaN never wins.
            if (value > best) {
                best = value;
                at = index;
            }
        }
    }
    values[lane] = best;
    indices[lane] = at;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = width / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            const float other = values[lane + stride];
            const uint otherAt = indices[lane + stride];
            // Greater value wins; ties go to the lower identifier. Sentinel is UINT_MAX, so a lane that saw nothing loses every tie.
            if (other > values[lane] || (other == values[lane] && otherAt < indices[lane])) {
                values[lane] = other;
                indices[lane] = otherAt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0) {
        const uint chosen = indices[0];
        tokens[p.slot] = chosen == ARGMAX_NONE ? 0u : chosen;
    }
}

struct MinPMaskParams {
    uint count;
    float temperature;
    float logMinP;
    uint forbiddenCount;
};

/// GPU-native Min-P logit masking (Nguyen et al., ICLR 2025): single 256-threadgroup dispatch
/// computes `maxLogit`, derives the exact log-space threshold `maxLogit + temperature * log(minP)`
/// (zero `exp` calls!), and masks sub-threshold & forbidden logits to `-INFINITY` in place.
kernel void min_p_mask_f32(
    device float *logits [[buffer(0)]],
    constant MinPMaskParams &p [[buffer(1)]],
    device const uint *forbidden [[buffer(2)]],
    uint lane [[thread_position_in_threadgroup]],
    uint width [[threads_per_threadgroup]]) {
    threadgroup float maxima[ARGMAX_THREADS];

    float best = -INFINITY;
    for (uint index = lane; index < p.count; index += width) {
        if (argmax_forbidden(index, forbidden, p.forbiddenCount)) {
            logits[index] = -INFINITY;
            continue;
        }
        const float value = logits[index];
        if (value > best) { best = value; }
    }
    maxima[lane] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = width / 2; stride > 0; stride >>= 1) {
        if (lane < stride && maxima[lane + stride] > maxima[lane]) {
            maxima[lane] = maxima[lane + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float maxLogit = maxima[0];
    if (!isfinite(maxLogit)) { return; }
    // p_i < minP * p_max  <==>  (z_i - z_max) / T < log(minP)  <==>  z_i < z_max + T * log(minP).
    const float threshold = maxLogit + p.temperature * p.logMinP;
    for (uint index = lane; index < p.count; index += width) {
        if (logits[index] < threshold) { logits[index] = -INFINITY; }
    }
}

struct GatherParams {
    /// Units one row decodes into: blocks-worth for a packed table, elements for a dense one.
    uint unitCount;
    /// Byte offset of the table inside its page-aligned buffer (same convention every GEMV uses): `bytesNoCopy` rounds down to a page, and a tensor starts wherever the file put it.
    uint weightOffset;
    uint rowStride;
    /// Which entry of the token buffer names the row to read.
    uint slot;
    /// Multiplier applied on the way out (Gemma's `sqrt(d)`, 1 elsewhere), not folded into the table: the table is the model's largest tensor and is mapped read-only.
    float scale;
    uint scaleOffset;
    uint biasOffset;
    uint groupsPerRow;
    /// Weights sharing one scale and bias.
    uint groupSize;
};

struct ScaleSink {
    device float *out;
    float scale;
    inline void emit(uint index, float weight) { out[index] = weight * scale; }
    inline void emit4(uint index, float4 weights) {
        *(device float4 *)(out + index) = weights * scale;
    }
};

/// Same decoders the GEMV and dequantise families call, so a row gathered on the device is bit-identical to what `BlockDequantiser` produces on the host -- required for a chained step's input to match an unchained one's.
#define GATHER_KERNEL(name, decoder)                                                \
    kernel void name(                                                               \
        device const uchar *tableBytes [[buffer(0)]],                               \
        device float *out [[buffer(1)]],                                            \
        constant GatherParams &p [[buffer(2)]],                                     \
        device const uint *tokens [[buffer(3)]],                                    \
        uint unit [[thread_position_in_grid]]) {                                    \
        if (unit >= p.unitCount) { return; }                                        \
        device const uchar *row =                                                   \
            tableBytes + p.weightOffset + (ulong)tokens[p.slot] * p.rowStride;      \
        ScaleSink sink{out, p.scale};                                               \
        decoder(row, unit, sink);                                                   \
    }

GATHER_KERNEL(gather_q2_K, decodeQ2_K)
GATHER_KERNEL(gather_q3_K, decodeQ3_K)
GATHER_KERNEL(gather_q4_0, decodeQ4_0)
GATHER_KERNEL(gather_q4_1, decodeQ4_1)
GATHER_KERNEL(gather_q5_0, decodeQ5_0)
GATHER_KERNEL(gather_q5_1, decodeQ5_1)
GATHER_KERNEL(gather_q8_0, decodeQ8_0)
GATHER_KERNEL(gather_q4_K, decodeQ4_K)
GATHER_KERNEL(gather_q5_K, decodeQ5_K)
GATHER_KERNEL(gather_q6_K, decodeQ6_K)
GATHER_KERNEL(gather_iq4_NL, decodeIQ4_NL)
GATHER_KERNEL(gather_iq4_XS, decodeIQ4_XS)
GATHER_KERNEL(gather_mxfp4, decodeMXFP4)
GATHER_KERNEL(gather_nvfp4, decodeNVFP4)
GATHER_KERNEL(gather_tq1_0, decodeTQ1_0)
GATHER_KERNEL(gather_tq2_0, decodeTQ2_0)

#define GATHER_MLX_KERNEL(name, decoder)                                            \
    kernel void name(                                                               \
        device const uchar *tableBytes [[buffer(0)]],                               \
        device float *out [[buffer(1)]],                                            \
        constant GatherParams &p [[buffer(2)]],                                     \
        device const uint *tokens [[buffer(3)]],                                    \
        device const uchar *scales [[buffer(4)]],                                   \
        device const uchar *biases [[buffer(5)]],                                   \
        uint unit [[thread_position_in_grid]]) {                                    \
        if (unit >= p.unitCount) { return; }                                        \
        const uint row = tokens[p.slot];                                            \
        ScaleSink sink{out, p.scale};                                               \
        decoder(tableBytes + p.weightOffset + (ulong)row * p.rowStride,             \
                scales + p.scaleOffset, biases + p.biasOffset,                      \
                row * p.groupsPerRow, p.groupSize, unit, sink);                     \
    }

GATHER_MLX_KERNEL(gather_mlx4, decodeMLX4)
GATHER_MLX_KERNEL(gather_mlx8, decodeMLX8)

/// `unitCount` is the row's element count here (not a block count) and loads are scalar: the table's offset inside its page-aligned buffer is an arbitrary multiple of four, so a `float4` load would need alignment the host can't promise.
kernel void gather_f32(
    device const uchar *tableBytes [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant GatherParams &p [[buffer(2)]],
    device const uint *tokens [[buffer(3)]],
    uint element [[thread_position_in_grid]]) {
    if (element >= p.unitCount) { return; }
    device const uchar *row = tableBytes + p.weightOffset + (ulong)tokens[p.slot] * p.rowStride;
    const float value = *(device const float *)(row + (ulong)element * 4);
    out[element] = value * p.scale;
}

/// Widening fp16 to fp32 is always exact, so this agrees with `BlockDequantiser` bit for bit -- the property the chained decode path rests on.
kernel void gather_f16(
    device const uchar *tableBytes [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant GatherParams &p [[buffer(2)]],
    device const uint *tokens [[buffer(3)]],
    uint element [[thread_position_in_grid]]) {
    if (element >= p.unitCount) { return; }
    device const uchar *row = tableBytes + p.weightOffset + (ulong)tokens[p.slot] * p.rowStride;
    out[element] = loadHalf(row + (ulong)element * 2) * p.scale;
}
