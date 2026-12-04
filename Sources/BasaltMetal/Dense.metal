#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "Normalisation.h"
using namespace metal;

/// weightOffset exists because `newBufferWithBytesNoCopy` demands page-alignment and a mapped tensor starts wherever the file put it. Declared with every field (not just the four these kernels read) because `Quantised.metal` declares the same struct from one Swift type -- a prefix that only happened to agree broke once already, when `hasResidual` was added in the middle.
struct GEMVParams {
    uint columns;      // k — the reduction length
    uint rowCount;     // n — output features
    uint rowStride;    // bytes between weight rows
    uint weightOffset; // bytes from the buffer's start to weight element 0
    uint unitsPerRow;  // quantised only: decode units one output row is made of
    uint groupSize;    // MLX only: weights sharing one scale and bias
    uint groupsPerRow; // MLX only: scale-plane groups per output row
    uint hasResidual;  // whether buffer(6) is a row to add to the product
    uint hasGain;      // normalising twins only: whether buffer(7) is a gain row
    float epsilon;     // normalising twins only: inside the square root
};

/// Folding the residual add into the projection removes 60 kernel launches a token (2 of every block's ~540, each ~3.1us of host encode) and changes no bit: the sum is the same two fp32 numbers added in the same order.
inline float add_residual(float total, device const float *residual, uint row,
                          uint hasResidual) {
    return hasResidual != 0 ? total + residual[row] : total;
}

#define ROWS_PER_THREADGROUP 8

/// fp32 accumulation isn't optional: fp16 loses low bits of a 3072-long reduction's partial sum past 2048 (why the coprocessor's fp16-accumulate mode is unusable here). `x` is fp32 (not fp16) so every GEMV in this module shares one activation type; it's cache-resident either way, so this doesn't change the weight-bytes-over-wall-time figure this kernel reports.
kernel void gemv_f16(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const float *residual [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * ROWS_PER_THREADGROUP + simdgroup;
    if (row >= p.rowCount) { return; }
    device const half *w = (device const half *)(weightBytes + p.weightOffset
                                                 + (ulong)row * p.rowStride);
    float total = 0;
    // Four at a time: 32 lanes x 8 bytes is one 256-byte coalesced request.
    const uint vectors = p.columns / 4;
    for (uint v = lane; v < vectors; v += 32) {
        const half4 wv = *(device const half4 *)(w + v * 4);
        const float4 xv = *(device const float4 *)(x + v * 4);
        total = fma((float)wv.x, xv.x, total);
        total = fma((float)wv.y, xv.y, total);
        total = fma((float)wv.z, xv.z, total);
        total = fma((float)wv.w, xv.w, total);
    }
    // Tail loop handles what a half4-unconditional read would miss: any row not a multiple of four would otherwise read past its end.
    for (uint c = vectors * 4 + lane; c < p.columns; c += 32) {
        total = fma((float)w[c], x[c], total);
    }
    total = simd_sum(total);
    if (lane == 0) { y[row] = add_residual(total, residual, row, p.hasResidual); }
}

/// `y = W · x` for fp32 weights and fp32 activations.
kernel void gemv_f32(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const float *residual [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * ROWS_PER_THREADGROUP + simdgroup;
    if (row >= p.rowCount) { return; }
    device const float *w = (device const float *)(weightBytes + p.weightOffset
                                                   + (ulong)row * p.rowStride);
    float total = 0;
    const uint vectors = p.columns / 4;
    for (uint v = lane; v < vectors; v += 32) {
        const float4 wv = *(device const float4 *)(w + v * 4);
        const float4 xv = *(device const float4 *)(x + v * 4);
        total = fma(wv.x, xv.x, total);
        total = fma(wv.y, xv.y, total);
        total = fma(wv.z, xv.z, total);
        total = fma(wv.w, xv.w, total);
    }
    for (uint c = vectors * 4 + lane; c < p.columns; c += 32) {
        total = fma(w[c], x[c], total);
    }
    total = simd_sum(total);
    if (lane == 0) { y[row] = add_residual(total, residual, row, p.hasResidual); }
}

// Reduction stands before the row guard: `rms_total` holds a `threadgroup_barrier`, and the guard is not uniform across a threadgroup.

/// `y = W · rms_norm(x)` for fp16 weights.
kernel void gemv_f16_norm(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const float *residual [[buffer(6)]],
    device const float *gain [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[RMS_SIMDGROUPS];
    const float scale = rms_scale(
        rms_total(rms_sum(x, p.columns, tid), lane, simdgroup, partial), p.columns,
        p.epsilon);
    const uint row = group * ROWS_PER_THREADGROUP + simdgroup;
    if (row >= p.rowCount) { return; }
    device const half *w = (device const half *)(weightBytes + p.weightOffset
                                                 + (ulong)row * p.rowStride);
    float total = 0;
    const uint vectors = p.columns / 4;
    for (uint v = lane; v < vectors; v += 32) {
        const half4 wv = *(device const half4 *)(w + v * 4);
        const float4 xv = *(device const float4 *)(x + v * 4);
        const float4 nv = rms_apply4(xv, scale, rms_gain4(gain, v * 4, p.hasGain));
        total = fma((float)wv.x, nv.x, total);
        total = fma((float)wv.y, nv.y, total);
        total = fma((float)wv.z, nv.z, total);
        total = fma((float)wv.w, nv.w, total);
    }
    for (uint c = vectors * 4 + lane; c < p.columns; c += 32) {
        total = fma(
            (float)w[c], rms_apply(x[c], scale, rms_gain(gain, c, p.hasGain)), total);
    }
    total = simd_sum(total);
    if (lane == 0) { y[row] = add_residual(total, residual, row, p.hasResidual); }
}

/// `y = W · x` for bfloat16 weights and fp32 activations.
inline float bf16_to_f32(ushort bits) {
    return as_type<float>((uint)bits << 16);
}

kernel void gemv_bf16(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const float *residual [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * ROWS_PER_THREADGROUP + simdgroup;
    if (row >= p.rowCount) { return; }
    device const ushort *w = (device const ushort *)(weightBytes + p.weightOffset
                                                     + (ulong)row * p.rowStride);
    float total = 0;
    const uint vectors = p.columns / 4;
    for (uint v = lane; v < vectors; v += 32) {
        const ushort4 wv = *(device const ushort4 *)(w + v * 4);
        const float4 xv = *(device const float4 *)(x + v * 4);
        total = fma(bf16_to_f32(wv.x), xv.x, total);
        total = fma(bf16_to_f32(wv.y), xv.y, total);
        total = fma(bf16_to_f32(wv.z), xv.z, total);
        total = fma(bf16_to_f32(wv.w), xv.w, total);
    }
    for (uint c = vectors * 4 + lane; c < p.columns; c += 32) {
        total = fma(bf16_to_f32(w[c]), x[c], total);
    }
    total = simd_sum(total);
    if (lane == 0) { y[row] = add_residual(total, residual, row, p.hasResidual); }
}

/// `y = W · rms_norm(x)` for bfloat16 weights.
kernel void gemv_bf16_norm(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const float *residual [[buffer(6)]],
    device const float *gain [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[RMS_SIMDGROUPS];
    const float scale = rms_scale(
        rms_total(rms_sum(x, p.columns, tid), lane, simdgroup, partial), p.columns,
        p.epsilon);
    const uint row = group * ROWS_PER_THREADGROUP + simdgroup;
    if (row >= p.rowCount) { return; }
    device const ushort *w = (device const ushort *)(weightBytes + p.weightOffset
                                                     + (ulong)row * p.rowStride);
    float total = 0;
    const uint vectors = p.columns / 4;
    for (uint v = lane; v < vectors; v += 32) {
        const ushort4 wv = *(device const ushort4 *)(w + v * 4);
        const float4 xv = *(device const float4 *)(x + v * 4);
        const float4 nv = rms_apply4(xv, scale, rms_gain4(gain, v * 4, p.hasGain));
        total = fma(bf16_to_f32(wv.x), nv.x, total);
        total = fma(bf16_to_f32(wv.y), nv.y, total);
        total = fma(bf16_to_f32(wv.z), nv.z, total);
        total = fma(bf16_to_f32(wv.w), nv.w, total);
    }
    for (uint c = vectors * 4 + lane; c < p.columns; c += 32) {
        total = fma(
            bf16_to_f32(w[c]), rms_apply(x[c], scale, rms_gain(gain, c, p.hasGain)), total);
    }
    total = simd_sum(total);
    if (lane == 0) { y[row] = add_residual(total, residual, row, p.hasResidual); }
}

/// `y = W · rms_norm(x)` for fp32 weights.
kernel void gemv_f32_norm(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const float *residual [[buffer(6)]],
    device const float *gain [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[RMS_SIMDGROUPS];
    const float scale = rms_scale(
        rms_total(rms_sum(x, p.columns, tid), lane, simdgroup, partial), p.columns,
        p.epsilon);
    const uint row = group * ROWS_PER_THREADGROUP + simdgroup;
    if (row >= p.rowCount) { return; }
    device const float *w = (device const float *)(weightBytes + p.weightOffset
                                                   + (ulong)row * p.rowStride);
    float total = 0;
    const uint vectors = p.columns / 4;
    for (uint v = lane; v < vectors; v += 32) {
        const float4 wv = *(device const float4 *)(w + v * 4);
        const float4 xv = *(device const float4 *)(x + v * 4);
        const float4 nv = rms_apply4(xv, scale, rms_gain4(gain, v * 4, p.hasGain));
        total = fma(wv.x, nv.x, total);
        total = fma(wv.y, nv.y, total);
        total = fma(wv.z, nv.z, total);
        total = fma(wv.w, nv.w, total);
    }
    for (uint c = vectors * 4 + lane; c < p.columns; c += 32) {
        total = fma(w[c], rms_apply(x[c], scale, rms_gain(gain, c, p.hasGain)), total);
    }
    total = simd_sum(total);
    if (lane == 0) { y[row] = add_residual(total, residual, row, p.hasResidual); }
}
