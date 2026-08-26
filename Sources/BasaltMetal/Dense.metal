// Dense kernels: unquantised GEMV and GEMM.
//
// Lifted from `/tmp/mlceiling/gpu.metal`, where `gemv_f16` measured 54.2-58.9
// GB/s across five LLM-shaped matrices against a 68.25 GB/s theoretical roof,
// and `gemm_f16_simd` measured 1244 GFLOP/s — 4.8x the register-tiled kernel in
// the same file. Two things did not survive contact with this package and are
// changed here, both marked at the site:
//
//   1. The probe multiplied `A · B` with both operands row-major. This engine's
//      layout contract is `C = A · Bᵀ`: weights are `n` rows of `k`, so the
//      reduction walks contiguous bytes on *both* operands. Only the cooperative
//      load of B changes — it becomes k-major exactly as A's already is.
//   2. The probe only ever ran square matrices whose extent was a multiple of
//      the tile. Real projections are not: 3072x8192 is a multiple of 64 but a
//      37-token prefill is not. Every global access is bounds-checked, and a
//      tile that straddles an edge stores through threadgroup memory rather than
//      with `simdgroup_store`, which writes a full 8x8 whatever the caller wants.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "Normalisation.h"
using namespace metal;

/// `k`, `n`, and the byte offset of the weight tensor inside its wrapping
/// buffer.
///
/// The offset exists because `newBufferWithBytesNoCopy` demands a page-aligned
/// pointer and a mapped tensor starts wherever the file put it. The host rounds
/// down to the page and passes the remainder here rather than copying a
/// gigabyte to buy alignment.
///
/// Declared with every field rather than the four these kernels read, because
/// `Quantised.metal` declares the same struct and the host sets it from one
/// Swift type. A prefix that happened to agree is a layout that breaks the first
/// time a field is added in the middle, which is exactly what `hasResidual` was.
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

/// Adds the residual row a fused projection was given, or hands the dot product
/// back untouched.
///
/// **Why a projection adds anything at all.** A transformer block ends
/// `residual + project(x)`, and a residual add is one pass over `n` floats
/// against a projection's `n · k` — free arithmetic behind a whole kernel
/// launch. Inside a compiled region a launch is not free: a decode step encodes
/// about 540 of them at a measured ~3.1 µs of host encode each, and two of every
/// block's launches are this add. Folding it into the projection that feeds it
/// removes sixty of them per token and changes no bit of the result — the sum is
/// the same two fp32 numbers added in the same order.
inline float add_residual(float total, device const float *residual, uint row,
                          uint hasResidual) {
    return hasResidual != 0 ? total + residual[row] : total;
}

// ------------------------------------------------------------------ GEMV
// One simdgroup per output row, eight rows per threadgroup.
//
// The probe used 256 threads per row with a threadgroup-memory reduction tree.
// This arrangement does the same total work with `simd_sum` alone — no
// threadgroup memory, no barrier — and both were measured here on the same
// clock before the other was deleted: 926 against 893 µs at 4096x4096, 1676
// against 1647 at 8192x4096, 2142 against 2142 at 11008x4096, and 5497 against
// 5713 at 16384x8192. They are the same kernel to within the noise of a machine
// that is not perfectly idle, so the simpler one is the one that ships.
#define ROWS_PER_THREADGROUP 8

/// `y = W · x` for fp16 weights and fp32 activations, accumulating in fp32.
///
/// Two departures from the probe, both about precision and neither costing
/// bandwidth. fp32 accumulation is not optional: a 3072-long reduction in fp16
/// loses the low bits of every partial sum once the running total passes 2048,
/// the same failure that makes the coprocessor's fp16-accumulate mode unusable.
/// And `x` is fp32 rather than fp16 so that every GEMV in this module — dense
/// and quantised alike — reads the same activation type. `x` is `k` elements
/// read once per row against `n * k` weight elements read once in total, so it
/// is served from cache and never reaches DRAM; the achieved figure this kernel
/// reports is weight bytes over wall time either way.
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
    // The probe read `half4` unconditionally and so read past the end of any
    // matrix whose row was not a multiple of four. The tail is handled instead.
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

// ------------------------------------------------- GEMV, normalising its own
//
// The two dense members of the twelve. Written out rather than generated
// because these two kernels are written out — they have no decoder to be
// templated over, and their vector loop and scalar tail are the reason. Every
// line of the normalisation itself is `Normalisation.h`'s, which is what makes
// the fold exact; see ``MetalGraphFusion/Fold/Kind/normalisedProjection``.
//
// The reduction stands before the row guard for the reason the quantised
// skeleton gives: `rms_total` holds a threadgroup barrier and the guard is not
// uniform across a threadgroup.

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
