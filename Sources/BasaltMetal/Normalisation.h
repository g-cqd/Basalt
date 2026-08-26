// The RMS normalisation, in one copy, for every kernel that evaluates one.
//
// **Floating-point addition is not associative, so a second spelling of this
// reduction is a second answer.** `rms_norm` reduces a row across 256 lanes in
// eight simdgroups: each lane walks the row with a stride of 256 accumulating
// `fma(v, v, sum)`, each simdgroup folds its lanes with `simd_sum`, and the
// eight partial sums are then added *in index order*. Change the stride, the
// simdgroup count, or the order the partials are summed, and the result moves in
// the last place — which is a different logit ranking often enough to be a
// different token, on a project whose correctness claim is byte-exactness
// against llama.cpp.
//
// So when a projection began evaluating the normalisation of its own operand —
// twelve GEMV kernels, ten packings and two dense — the reduction did not get
// re-typed into each of them. It lives here, and `Fused.metal` and
// `Quantised.metal` and `Dense.metal` all call the same four functions. That is
// the same discipline `Rotary.h` holds for the key rotation the cache append
// absorbed, and for the same reason: the fold's whole claim is that it changes
// no bit, and one copy of the arithmetic is what makes the claim structural
// rather than hopeful.
//
// ### The pragmas are load-bearing
//
// Metal compiles with fast math, which permits both reassociation and
// contraction. Two call sites of the same inline function can therefore be
// optimised differently — one feeding a store and one feeding an `fma` — and
// `(v * scale) * gain` is free to become `v * (scale * gain)`, which differs in
// the last place. `#pragma clang fp` pins the association and the contraction on
// the instructions themselves, so the flags survive inlining and every caller
// gets the same arithmetic. ``MetalNormalisedGEMVTests`` checks that on the
// device against `rms_norm`'s own output rather than trusting it.
#ifndef BASALT_NORMALISATION_H
#define BASALT_NORMALISATION_H

#include <metal_stdlib>
using namespace metal;

/// 256 threads, eight simdgroups of 32.
///
/// Load-bearing rather than an occupancy knob: the stride of the accumulation
/// loop and the number of partial sums are both this, so a kernel that reduced
/// at another width would produce another number. Every GEMV in this module
/// already runs 256 threads as eight simdgroups — one output row each — which is
/// what makes a normalising GEMV able to reproduce the figure at all.
#define RMS_THREADS 256
#define RMS_SIMDGROUPS 8

/// This thread's share of `sum(row²)`, striding by the threadgroup width.
///
/// - Parameter tid: `thread_index_in_threadgroup`, so lane `t` takes elements
///   `t`, `t + 256`, `t + 512`, ...
inline float rms_sum(device const float *row, uint rowLength, uint tid) {
#pragma clang fp contract(off) reassociate(off)
    float sum = 0.0f;
    for (uint i = tid; i < rowLength; i += RMS_THREADS) {
        const float value = row[i];
        sum = fma(value, value, sum);
    }
    return sum;
}

/// The whole threadgroup's sum, folded simdgroup by simdgroup and then in index
/// order.
///
/// **Every thread of the threadgroup must reach this**, because of the barrier.
/// A GEMV puts one output row on each simdgroup and returns early from the rows
/// past the end of the matrix — which is *not* uniform across the threadgroup —
/// so a normalising GEMV calls this before that guard rather than after it.
///
/// - Parameter partial: `RMS_SIMDGROUPS` floats of threadgroup scratch.
inline float rms_total(float sum, uint lane, uint sg, threadgroup float *partial) {
#pragma clang fp contract(off) reassociate(off)
    sum = simd_sum(sum);
    if (lane == 0) { partial[sg] = sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < RMS_SIMDGROUPS; ++s) { total += partial[s]; }
    return total;
}

/// `1 / sqrt(mean + ε)`.
///
/// The epsilon goes inside the square root, which is where every implementation
/// this engine must agree with puts it; outside, it would change the result by
/// about half a percent at typical magnitudes — small enough to look like
/// rounding and large enough to shift a logit ranking.
inline float rms_scale(float total, uint rowLength, float epsilon) {
#pragma clang fp contract(off) reassociate(off)
    return 1.0f / sqrt(total / (float)rowLength + epsilon);
}

/// One normalised element.
///
/// Takes the gain as a value rather than a pointer and a flag so that a caller
/// which has already loaded four of them does not have to load them again — and
/// so that the expression whose association matters is one line with nothing
/// else in it. A kernel with no gain passes `1.0f`, which is exact.
inline float rms_apply(float value, float scale, float gain) {
#pragma clang fp contract(off) reassociate(off)
    return value * scale * gain;
}

/// Four normalised elements, element for element what ``rms_apply`` gives.
///
/// Written out as four scalar calls rather than as `values * scale * gains`
/// because the vector form is a *different expression*, and this file's whole
/// job is that there is one. The loads either side of it are still vector loads;
/// only the arithmetic is spelled once.
inline float4 rms_apply4(float4 values, float scale, float4 gains) {
    return float4(
        rms_apply(values.x, scale, gains.x), rms_apply(values.y, scale, gains.y),
        rms_apply(values.z, scale, gains.z), rms_apply(values.w, scale, gains.w));
}

/// The gain at `index`, or `1.0f` for a normalisation that has none.
///
/// **Loaded unconditionally and then selected**, rather than guarded. Buffer 7
/// is bound whether or not the normalisation carries a gain — an argument a
/// kernel declares and a dispatch leaves empty fails Metal's validation layer —
/// and where it carries none the binding points at the activation, which is at
/// least as long. So the load is always in bounds and the flag decides only
/// which value is used, which keeps a warp together.
inline float rms_gain(device const float *gain, uint index, uint hasGain) {
    return hasGain != 0 ? gain[index] : 1.0f;
}

/// Four of them. `index` is a multiple of four at every call site, so the vector
/// load is sixteen-byte aligned against a buffer whose base is page-aligned.
inline float4 rms_gain4(device const float *gain, uint index, uint hasGain) {
    const float4 loaded = *(device const float4 *)(gain + index);
    return hasGain != 0 ? loaded : float4(1.0f);
}

#endif  // BASALT_NORMALISATION_H
