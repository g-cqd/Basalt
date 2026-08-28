// FP addition isn't associative and Metal's fast math would let inlining diverge it per call site, so every function here pins its arithmetic with `#pragma clang fp contract(off) reassociate(off)` and this file holds the only copy (called by `Fused.metal`, `Quantised.metal` and `Dense.metal`) -- a second spelling or a second width is a second, differently-rounded answer, which is enough to flip a logit ranking.
#ifndef BASALT_NORMALISATION_H
#define BASALT_NORMALISATION_H

#include <metal_stdlib>
using namespace metal;

#define RMS_THREADS 256
#define RMS_SIMDGROUPS 8

inline float rms_sum(device const float *row, uint rowLength, uint tid) {
#pragma clang fp contract(off) reassociate(off)
    float sum = 0.0f;
    for (uint i = tid; i < rowLength; i += RMS_THREADS) {
        const float value = row[i];
        sum = fma(value, value, sum);
    }
    return sum;
}

// Every thread must reach this (it contains a threadgroup_barrier): a GEMV's early return for rows past the matrix end is not uniform across the threadgroup, so a normalising GEMV calls this before that guard, not after.
inline float rms_total(float sum, uint lane, uint sg, threadgroup float *partial) {
#pragma clang fp contract(off) reassociate(off)
    sum = simd_sum(sum);
    if (lane == 0) { partial[sg] = sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < RMS_SIMDGROUPS; ++s) { total += partial[s]; }
    return total;
}

// epsilon is inside the sqrt (matching every implementation this engine must agree with); outside, it shifts the result ~0.5% -- enough to change a logit ranking.
inline float rms_scale(float total, uint rowLength, float epsilon) {
#pragma clang fp contract(off) reassociate(off)
    return 1.0f / sqrt(total / (float)rowLength + epsilon);
}

inline float rms_apply(float value, float scale, float gain) {
#pragma clang fp contract(off) reassociate(off)
    return value * scale * gain;
}

// Four scalar `rms_apply` calls, not `values * scale * gains`: the vector form is a different expression (could fuse/round differently), and this file's whole job is that there is only one expression.
inline float4 rms_apply4(float4 values, float scale, float4 gains) {
    return float4(
        rms_apply(values.x, scale, gains.x), rms_apply(values.y, scale, gains.y),
        rms_apply(values.z, scale, gains.z), rms_apply(values.w, scale, gains.w));
}

// Loaded unconditionally then selected, not guarded: buffer 7 must be bound regardless (an unbound declared argument fails Metal's validation layer), and where there's no gain it's bound to the activation buffer itself (at least as long), so the always-in-bounds load just keeps the warp together.
inline float rms_gain(device const float *gain, uint index, uint hasGain) {
    return hasGain != 0 ? gain[index] : 1.0f;
}

inline float4 rms_gain4(device const float *gain, uint index, uint hasGain) {
    const float4 loaded = *(device const float4 *)(gain + index);
    return hasGain != 0 ? loaded : float4(1.0f);
}

#endif  // BASALT_NORMALISATION_H
