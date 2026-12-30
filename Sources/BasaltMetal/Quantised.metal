// In-register decode only: unpacking to scratch first measured 15ms vs 11ms fp32 for a 3072x3072 Q4_K decode GEMV -- unpacking costs more than the bytes it saves.
// Units are 4 packed bytes, not a whole block: a whole-block unit measured 10 GB/s against a 55 GB/s roof (adjacent lanes 144 bytes apart, 32 cache lines a warp); 4 bytes keeps one warp-wide access contiguous.
#include <metal_stdlib>
using namespace metal;

#include "QuantisedDecoders.h"
#include "Activation.h"

struct GEMVParams {
    uint columns;      // k — the reduction length
    uint rowCount;     // n — output features
    uint rowStride;    // bytes between weight rows
    uint weightOffset; // bytes from the buffer's start to weight element 0
    uint unitsPerRow;  // decode units one output row is made of
    uint groupSize;    // MLX only: weights sharing one scale and bias
    uint groupsPerRow; // MLX only: scale-plane groups per output row
    uint hasResidual;  // whether buffer(6) is a row to add to the product
    uint hasGain;      // normalising twins only: whether buffer(7) is a gain row
    float epsilon;     // normalising twins only: inside the square root
    uint upWeightOffset; // SwiGLU/GeGLU twins only: bytes from buffer(8)'s start to the up weights
    uint gateActivation; // 0 = silu, 1 = geluTanh, 2 = gelu
};

inline float add_residual(float total, device const float *residual, uint row,
                          uint hasResidual) {
    return hasResidual != 0 ? total + residual[row] : total;
}

struct DequantiseParams {
    uint unitCount;
    uint weightOffset;
    uint groupSize;
    uint groupsPerRow;
};

#define ROWS_PER_THREADGROUP 8

#define GEMV_KERNEL(name, decoder)                                                  \
    kernel void name(                                                               \
        device const uchar *weightBytes [[buffer(0)]],                              \
        device const float *x [[buffer(1)]],                                        \
        device float *y [[buffer(2)]],                                              \
        constant GEMVParams &p [[buffer(3)]],                                       \
        device const float *residual [[buffer(6)]],                                 \
        uint group [[threadgroup_position_in_grid]],                                \
        uint simdgroup [[simdgroup_index_in_threadgroup]],                          \
        uint lane [[thread_index_in_simdgroup]]) {                                  \
        const uint row = group * ROWS_PER_THREADGROUP + simdgroup;                  \
        if (row >= p.rowCount) { return; }                                          \
        device const uchar *w =                                                     \
            weightBytes + p.weightOffset + (ulong)row * p.rowStride;                \
        DotSink sink{x, 0.0f};                                                      \
        for (uint u = lane; u < p.unitsPerRow; u += 32) { decoder(w, u, sink); }    \
        const float total = simd_sum(sink.total);                                   \
        if (lane == 0) {                                                            \
            y[row] = add_residual(total, residual, row, p.hasResidual);             \
        }                                                                           \
    }

/// Twelve of these exist because there are twelve GEMVs: a shared normalize-then-store launch was priced at 361 launches/301 groups against this fused form's 361/241 (``MetalFoldPricingTests``); the barrier a separate launch needs isn't free either.
/// `rms_total`'s `threadgroup_barrier` must be reached by every simdgroup, and `row >= p.rowCount` is true for some simdgroups of the last threadgroup when the width isn't a multiple of eight -- so every thread reduces before the tail returns.
#define GEMV_NORM_KERNEL(name, decoder)                                             \
    kernel void name(                                                               \
        device const uchar *weightBytes [[buffer(0)]],                              \
        device const float *x [[buffer(1)]],                                        \
        device float *y [[buffer(2)]],                                              \
        constant GEMVParams &p [[buffer(3)]],                                       \
        device const float *residual [[buffer(6)]],                                 \
        device const float *gain [[buffer(7)]],                                     \
        uint group [[threadgroup_position_in_grid]],                                \
        uint tid [[thread_index_in_threadgroup]],                                   \
        uint simdgroup [[simdgroup_index_in_threadgroup]],                          \
        uint lane [[thread_index_in_simdgroup]]) {                                  \
        threadgroup float partial[RMS_SIMDGROUPS];                                  \
        const float scale = rms_scale(                                              \
            rms_total(rms_sum(x, p.columns, tid), lane, simdgroup, partial),        \
            p.columns, p.epsilon);                                                  \
        const uint row = group * ROWS_PER_THREADGROUP + simdgroup;                  \
        if (row >= p.rowCount) { return; }                                          \
        device const uchar *w =                                                     \
            weightBytes + p.weightOffset + (ulong)row * p.rowStride;                \
        NormDotSink sink{x, gain, scale, p.hasGain, 0.0f};                          \
        for (uint u = lane; u < p.unitsPerRow; u += 32) { decoder(w, u, sink); }    \
        const float total = simd_sum(sink.total);                                   \
        if (lane == 0) {                                                            \
            y[row] = add_residual(total, residual, row, p.hasResidual);             \
        }                                                                           \
    }

/// Two barriers, both required: `rms_total`'s for the scale, and a second after the staging loop so every simdgroup reads a fully-written row; both must be reached by the whole threadgroup for the same reason as above.
#define GEMV_NORM_STAGED_KERNEL(name, decoder)                                      \
    kernel void name(                                                               \
        device const uchar *weightBytes [[buffer(0)]],                              \
        device const float *x [[buffer(1)]],                                        \
        device float *y [[buffer(2)]],                                              \
        constant GEMVParams &p [[buffer(3)]],                                       \
        device const float *residual [[buffer(6)]],                                 \
        device const float *gain [[buffer(7)]],                                     \
        threadgroup float *staged [[threadgroup(0)]],                               \
        uint group [[threadgroup_position_in_grid]],                                \
        uint tid [[thread_index_in_threadgroup]],                                   \
        uint simdgroup [[simdgroup_index_in_threadgroup]],                          \
        uint lane [[thread_index_in_simdgroup]]) {                                  \
        threadgroup float partial[RMS_SIMDGROUPS];                                  \
        const float scale = rms_scale(                                              \
            rms_total(rms_sum(x, p.columns, tid), lane, simdgroup, partial),        \
            p.columns, p.epsilon);                                                  \
        for (uint i = tid; i < p.columns; i += RMS_THREADS) {                       \
            staged[i] = rms_apply(x[i], scale, rms_gain(gain, i, p.hasGain));       \
        }                                                                           \
        threadgroup_barrier(mem_flags::mem_threadgroup);                            \
        const uint row = group * ROWS_PER_THREADGROUP + simdgroup;                  \
        if (row >= p.rowCount) { return; }                                          \
        device const uchar *w =                                                     \
            weightBytes + p.weightOffset + (ulong)row * p.rowStride;                \
        StagedDotSink sink{staged, 0.0f};                                           \
        for (uint u = lane; u < p.unitsPerRow; u += 32) { decoder(w, u, sink); }    \
        const float total = simd_sum(sink.total);                                   \
        if (lane == 0) {                                                            \
            y[row] = add_residual(total, residual, row, p.hasResidual);             \
        }                                                                           \
    }

#define DEQUANTISE_KERNEL(name, decoder)                                            \
    kernel void name(                                                               \
        device const uchar *weightBytes [[buffer(0)]],                              \
        device float *out [[buffer(1)]],                                            \
        constant DequantiseParams &p [[buffer(2)]],                                 \
        uint unit [[thread_position_in_grid]]) {                                    \
        if (unit >= p.unitCount) { return; }                                        \
        StoreSink sink{out};                                                        \
        decoder(weightBytes + p.weightOffset, unit, sink);                          \
    }

/// Separate fp16 family, not a downcast pass after fp32: the fp32 intermediate would be the largest allocation in the process (113 MB for this model's head) just to be read once and halved.
#define DEQUANTISE_HALF_KERNEL(name, decoder)                                       \
    kernel void name(                                                               \
        device const uchar *weightBytes [[buffer(0)]],                              \
        device half *out [[buffer(1)]],                                             \
        constant DequantiseParams &p [[buffer(2)]],                                 \
        uint unit [[thread_position_in_grid]]) {                                    \
        if (unit >= p.unitCount) { return; }                                        \
        HalfStoreSink sink{out};                                                    \
        decoder(weightBytes + p.weightOffset, unit, sink);                          \
    }

/// Two positions per weight read (`DotSink2`): a speculative verify pass over two tokens costs one decode step's weight bytes
/// instead of a tiled GEMM's padded tile. No residual or normalisation fold: those fold only at one position.
#define GEMV2_KERNEL(name, decoder)                                                 \
    kernel void name(                                                               \
        device const uchar *weightBytes [[buffer(0)]],                              \
        device const float *x [[buffer(1)]],                                        \
        device float *y [[buffer(2)]],                                              \
        constant GEMVParams &p [[buffer(3)]],                                       \
        uint group [[threadgroup_position_in_grid]],                                \
        uint simdgroup [[simdgroup_index_in_threadgroup]],                          \
        uint lane [[thread_index_in_simdgroup]]) {                                  \
        const uint row = group * ROWS_PER_THREADGROUP + simdgroup;                  \
        if (row >= p.rowCount) { return; }                                          \
        device const uchar *w =                                                     \
            weightBytes + p.weightOffset + (ulong)row * p.rowStride;                \
        DotSink2 sink{x, p.columns, 0.0f, 0.0f};                                    \
        for (uint u = lane; u < p.unitsPerRow; u += 32) { decoder(w, u, sink); }    \
        const float first = simd_sum(sink.total0);                                  \
        const float second = simd_sum(sink.total1);                                 \
        if (lane == 0) {                                                            \
            y[row] = first;                                                         \
            y[p.rowCount + row] = second;                                           \
        }                                                                           \
    }

GEMV2_KERNEL(gemv2_q4_0, decodeQ4_0)
GEMV2_KERNEL(gemv2_q4_K, decodeQ4_K)
GEMV2_KERNEL(gemv2_q5_K, decodeQ5_K)
GEMV2_KERNEL(gemv2_q6_K, decodeQ6_K)

/// `gemv_q4_K_blk`'s decomposition at two positions: one output row a simdgroup instead of two, and for each position the
/// expressions that kernel evaluates for a row, so each position's total is a decode step's. The block's scales and nibbles are
/// read once for both positions.
kernel void gemv2_q4_K_blk(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * ROWS_PER_THREADGROUP + simdgroup;
    if (row >= p.rowCount) { return; }
    const ushort stream = lane / 8;
    const ushort it = lane % 8, iq = it / 4, ir = it % 4;
    const uint blocks = p.unitsPerRow / 32;
    device const uchar *w = weightBytes + p.weightOffset + (ulong)row * p.rowStride;
    float sumf[2] = {0.0f, 0.0f};
    for (uint ib = stream; ib < blocks; ib += 4) {
        const uint at = ib * 256 + 64 * iq + 8 * ir;
        device const uchar *b = w + (ulong)ib * 144;
        const float d = loadHalf(b), dmin = loadHalf(b + 2);
        device const uchar *sc = b + 4 + 2 * iq;
        const uchar s0 = sc[0], s1 = sc[1], s4 = sc[4];
        const uchar s5 = sc[5], s8 = sc[8], s9 = sc[9];
        const float scale0 = (float)(s0 & 0x3F), scale1 = (float)(s1 & 0x3F);
        const float min0 = (float)(s4 & 0x3F), min1 = (float)(s5 & 0x3F);
        const float scale2 = (float)((s8 & 0x0F) | ((s0 & 0xC0) >> 2));
        const float scale3 = (float)((s9 & 0x0F) | ((s1 & 0xC0) >> 2));
        const float min2 = (float)((s8 >> 4) | ((s4 & 0xC0) >> 2));
        const float min3 = (float)((s9 >> 4) | ((s5 & 0xC0) >> 2));
        device const uchar *q = b + 16 + 32 * iq + 8 * ir;
        const uchar4 a0 = load4(q), a1 = load4(q + 4);
        const uchar4 c0 = load4(q + 64), c1 = load4(q + 68);
        for (short position = 0; position < 2; ++position) {
            device const float *xs = x + (ulong)position * p.columns + at;
            const float4 yl0 = *(device const float4 *)(xs + 0);
            const float4 yl1 = *(device const float4 *)(xs + 4);
            const float4 yl2 = *(device const float4 *)(xs + 32);
            const float4 yl3 = *(device const float4 *)(xs + 36);
            const float4 yh0 = *(device const float4 *)(xs + 128);
            const float4 yh1 = *(device const float4 *)(xs + 132);
            const float4 yh2 = *(device const float4 *)(xs + 160);
            const float4 yh3 = *(device const float4 *)(xs + 164);
            const float sumy0 = dot(yl0, 1.0f) + dot(yl1, 1.0f);
            const float sumy1 = dot(yl2, 1.0f) + dot(yl3, 1.0f);
            const float sumy2 = dot(yh0, 1.0f) + dot(yh1, 1.0f);
            const float sumy3 = dot(yh2, 1.0f) + dot(yh3, 1.0f);
            float4 lo = float4(a0 & 0x0F) * yl0;
            lo = fma(float4(a1 & 0x0F), yl1, lo);
            float4 hi = float4(a0 >> 4) * yl2;
            hi = fma(float4(a1 >> 4), yl3, hi);
            float4 lo2 = float4(c0 & 0x0F) * yh0;
            lo2 = fma(float4(c1 & 0x0F), yh1, lo2);
            float4 hi2 = float4(c0 >> 4) * yh2;
            hi2 = fma(float4(c1 >> 4), yh3, hi2);
            sumf[position] += d * (dot(lo, 1.0f) * scale0 + dot(hi, 1.0f) * scale1
                                   + dot(lo2, 1.0f) * scale2 + dot(hi2, 1.0f) * scale3)
                - dmin * (sumy0 * min0 + sumy1 * min1 + sumy2 * min2 + sumy3 * min3);
        }
    }
    const float first = simd_sum(sumf[0]);
    const float second = simd_sum(sumf[1]);
    if (lane == 0) {
        y[row] = first;
        y[p.rowCount + row] = second;
    }
}

/// `gemv_q6_K_blk` at two positions, 2 rows per simdgroup (`16` rows/TG), keeping packed bytes of both rows in
/// 6 uint32 registers and streaming one activation quarter (`a, b`) at a time across both rows to halve register
/// pressure and saturate unified-memory bandwidth on Apple Silicon AGX.
kernel void gemv2_q6_K_blk(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint base = (group * ROWS_PER_THREADGROUP + simdgroup) * 2;
    if (base >= p.rowCount) { return; }
    const uint spare = p.rowCount - 1 - base;
    device const uchar *row0 = weightBytes + p.weightOffset + (ulong)base * p.rowStride;
    device const uchar *row1 = weightBytes + p.weightOffset + (ulong)(base + min(1u, spare)) * p.rowStride;
    const ushort stream = lane / 16, tid = lane % 16;
    const ushort ip = tid / 8, il = tid % 8, l0 = 4 * il;
    const ushort is = 8 * ip + l0 / 16;
    const uint blocks = p.unitsPerRow / 64;
    float sum00 = 0.0f, sum01 = 0.0f;
    float sum10 = 0.0f, sum11 = 0.0f;
    device const float *x0Base = x;
    device const float *x1Base = x + p.columns;
    for (uint ib = stream; ib < blocks; ib += 2) {
        const uint at = ib * 256 + 128 * ip + l0;
        device const uchar *b0 = row0 + (ulong)ib * 210;
        device const uchar *b1 = row1 + (ulong)ib * 210;
        const float d0 = loadHalf(b0 + 208);
        const float d1 = loadHalf(b1 + 208);
        device const uchar *sc0 = b0 + 192 + is;
        device const uchar *sc1 = b1 + 192 + is;
        const uchar4 q1_0 = load4(b0 + 64 * ip + l0);
        const uchar4 q2_0 = load4(b0 + 64 * ip + l0 + 32);
        const uchar4 qh_0 = load4(b0 + 128 + 32 * ip + l0);
        const uchar4 q1_1 = load4(b1 + 64 * ip + l0);
        const uchar4 q2_1 = load4(b1 + 64 * ip + l0 + 32);
        const uchar4 qh_1 = load4(b1 + 128 + 32 * ip + l0);
        float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
        {
            const float4 a = *(device const float4 *)(x0Base + at + 0);
            const float4 b = *(device const float4 *)(x1Base + at + 0);
            const float4 v0 = float4(short4(q1_0 & 0x0F) + short4((qh_0 & 0x03) << 4) - 32);
            const float s0 = (float)signedByte(sc0[0]);
            acc00 = fma(dot(a, v0), s0, acc00);
            acc01 = fma(dot(b, v0), s0, acc01);
            const float4 v1 = float4(short4(q1_1 & 0x0F) + short4((qh_1 & 0x03) << 4) - 32);
            const float s1 = (float)signedByte(sc1[0]);
            acc10 = fma(dot(a, v1), s1, acc10);
            acc11 = fma(dot(b, v1), s1, acc11);
        }
        {
            const float4 a = *(device const float4 *)(x0Base + at + 32);
            const float4 b = *(device const float4 *)(x1Base + at + 32);
            const float4 v0 = float4(short4(q2_0 & 0x0F) + short4((qh_0 & 0x0C) << 2) - 32);
            const float s0 = (float)signedByte(sc0[2]);
            acc00 = fma(dot(a, v0), s0, acc00);
            acc01 = fma(dot(b, v0), s0, acc01);
            const float4 v1 = float4(short4(q2_1 & 0x0F) + short4((qh_1 & 0x0C) << 2) - 32);
            const float s1 = (float)signedByte(sc1[2]);
            acc10 = fma(dot(a, v1), s1, acc10);
            acc11 = fma(dot(b, v1), s1, acc11);
        }
        {
            const float4 a = *(device const float4 *)(x0Base + at + 64);
            const float4 b = *(device const float4 *)(x1Base + at + 64);
            const float4 v0 = float4(short4(q1_0 >> 4) + short4(qh_0 & 0x30) - 32);
            const float s0 = (float)signedByte(sc0[4]);
            acc00 = fma(dot(a, v0), s0, acc00);
            acc01 = fma(dot(b, v0), s0, acc01);
            const float4 v1 = float4(short4(q1_1 >> 4) + short4(qh_1 & 0x30) - 32);
            const float s1 = (float)signedByte(sc1[4]);
            acc10 = fma(dot(a, v1), s1, acc10);
            acc11 = fma(dot(b, v1), s1, acc11);
        }
        {
            const float4 a = *(device const float4 *)(x0Base + at + 96);
            const float4 b = *(device const float4 *)(x1Base + at + 96);
            const float4 v0 = float4(short4(q2_0 >> 4) + short4((qh_0 & 0xC0) >> 2) - 32);
            const float s0 = (float)signedByte(sc0[6]);
            acc00 = fma(dot(a, v0), s0, acc00);
            acc01 = fma(dot(b, v0), s0, acc01);
            const float4 v1 = float4(short4(q2_1 >> 4) + short4((qh_1 & 0xC0) >> 2) - 32);
            const float s1 = (float)signedByte(sc1[6]);
            acc10 = fma(dot(a, v1), s1, acc10);
            acc11 = fma(dot(b, v1), s1, acc11);
        }
        sum00 = fma(d0, acc00, sum00);
        sum01 = fma(d0, acc01, sum01);
        sum10 = fma(d1, acc10, sum10);
        sum11 = fma(d1, acc11, sum11);
    }
    const float r0p0 = simd_sum(sum00);
    const float r0p1 = simd_sum(sum01);
    const float r1p0 = simd_sum(sum10);
    const float r1p1 = simd_sum(sum11);
    if (lane == 0) {
        y[base] = r0p0;
        y[p.rowCount + base] = r0p1;
        if (base + 1 < p.rowCount) {
            y[base + 1] = r1p0;
            y[p.rowCount + base + 1] = r1p1;
        }
    }
}

/// Two-position SwiGLU twin of `gemv2_q6_K_blk`: slot 0 is the gate row, slot 1 the same row of up weights
/// (`buffer(8)` at `p.upWeightOffset`), computing `act(Wg·x_t) * (Wu·x_t)` for both positions `t ∈ {0, 1}`
/// in one launch, cutting 96 dispatches and 64 barriers per MTP verify pass on 32-layer Q6_K models.
kernel void gemv2_q6_K_blk_swiglu(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const uchar *upBytes [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint base = group * ROWS_PER_THREADGROUP + simdgroup;
    if (base >= p.rowCount) { return; }
    device const uchar *row0 = weightBytes + p.weightOffset + (ulong)base * p.rowStride;
    device const uchar *row1 = upBytes + p.upWeightOffset + (ulong)base * p.rowStride;
    const ushort stream = lane / 16, tid = lane % 16;
    const ushort ip = tid / 8, il = tid % 8, l0 = 4 * il;
    const ushort is = 8 * ip + l0 / 16;
    const uint blocks = p.unitsPerRow / 64;
    float sum00 = 0.0f, sum01 = 0.0f;
    float sum10 = 0.0f, sum11 = 0.0f;
    device const float *x0Base = x;
    device const float *x1Base = x + p.columns;
    for (uint ib = stream; ib < blocks; ib += 2) {
        const uint at = ib * 256 + 128 * ip + l0;
        device const uchar *b0 = row0 + (ulong)ib * 210;
        device const uchar *b1 = row1 + (ulong)ib * 210;
        const float d0 = loadHalf(b0 + 208);
        const float d1 = loadHalf(b1 + 208);
        device const uchar *sc0 = b0 + 192 + is;
        device const uchar *sc1 = b1 + 192 + is;
        const uchar4 q1_0 = load4(b0 + 64 * ip + l0);
        const uchar4 q2_0 = load4(b0 + 64 * ip + l0 + 32);
        const uchar4 qh_0 = load4(b0 + 128 + 32 * ip + l0);
        const uchar4 q1_1 = load4(b1 + 64 * ip + l0);
        const uchar4 q2_1 = load4(b1 + 64 * ip + l0 + 32);
        const uchar4 qh_1 = load4(b1 + 128 + 32 * ip + l0);
        float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
        {
            const float4 a = *(device const float4 *)(x0Base + at + 0);
            const float4 b = *(device const float4 *)(x1Base + at + 0);
            const float4 v0 = float4(short4(q1_0 & 0x0F) + short4((qh_0 & 0x03) << 4) - 32);
            const float s0 = (float)signedByte(sc0[0]);
            acc00 = fma(dot(a, v0), s0, acc00);
            acc01 = fma(dot(b, v0), s0, acc01);
            const float4 v1 = float4(short4(q1_1 & 0x0F) + short4((qh_1 & 0x03) << 4) - 32);
            const float s1 = (float)signedByte(sc1[0]);
            acc10 = fma(dot(a, v1), s1, acc10);
            acc11 = fma(dot(b, v1), s1, acc11);
        }
        {
            const float4 a = *(device const float4 *)(x0Base + at + 32);
            const float4 b = *(device const float4 *)(x1Base + at + 32);
            const float4 v0 = float4(short4(q2_0 & 0x0F) + short4((qh_0 & 0x0C) << 2) - 32);
            const float s0 = (float)signedByte(sc0[2]);
            acc00 = fma(dot(a, v0), s0, acc00);
            acc01 = fma(dot(b, v0), s0, acc01);
            const float4 v1 = float4(short4(q2_1 & 0x0F) + short4((qh_1 & 0x0C) << 2) - 32);
            const float s1 = (float)signedByte(sc1[2]);
            acc10 = fma(dot(a, v1), s1, acc10);
            acc11 = fma(dot(b, v1), s1, acc11);
        }
        {
            const float4 a = *(device const float4 *)(x0Base + at + 64);
            const float4 b = *(device const float4 *)(x1Base + at + 64);
            const float4 v0 = float4(short4(q1_0 >> 4) + short4(qh_0 & 0x30) - 32);
            const float s0 = (float)signedByte(sc0[4]);
            acc00 = fma(dot(a, v0), s0, acc00);
            acc01 = fma(dot(b, v0), s0, acc01);
            const float4 v1 = float4(short4(q1_1 >> 4) + short4(qh_1 & 0x30) - 32);
            const float s1 = (float)signedByte(sc1[4]);
            acc10 = fma(dot(a, v1), s1, acc10);
            acc11 = fma(dot(b, v1), s1, acc11);
        }
        {
            const float4 a = *(device const float4 *)(x0Base + at + 96);
            const float4 b = *(device const float4 *)(x1Base + at + 96);
            const float4 v0 = float4(short4(q2_0 >> 4) + short4((qh_0 & 0xC0) >> 2) - 32);
            const float s0 = (float)signedByte(sc0[6]);
            acc00 = fma(dot(a, v0), s0, acc00);
            acc01 = fma(dot(b, v0), s0, acc01);
            const float4 v1 = float4(short4(q2_1 >> 4) + short4((qh_1 & 0xC0) >> 2) - 32);
            const float s1 = (float)signedByte(sc1[6]);
            acc10 = fma(dot(a, v1), s1, acc10);
            acc11 = fma(dot(b, v1), s1, acc11);
        }
        sum00 = fma(d0, acc00, sum00);
        sum01 = fma(d0, acc01, sum01);
        sum10 = fma(d1, acc10, sum10);
        sum11 = fma(d1, acc11, sum11);
    }
    const float gate0 = simd_sum(sum00);
    const float gate1 = simd_sum(sum01);
    const float up0 = simd_sum(sum10);
    const float up1 = simd_sum(sum11);
    if (lane == 0) {
        STORE_GATED(y[base], gate0, up0, p.gateActivation)
        STORE_GATED(y[p.rowCount + base], gate1, up1, p.gateActivation)
    }
}

GEMV_KERNEL(gemv_q4_0, decodeQ4_0)
GEMV_KERNEL(gemv_q4_1, decodeQ4_1)
GEMV_KERNEL(gemv_q5_0, decodeQ5_0)
GEMV_KERNEL(gemv_q5_1, decodeQ5_1)
GEMV_KERNEL(gemv_q8_0, decodeQ8_0)
GEMV_KERNEL(gemv_q4_K, decodeQ4_K)
GEMV_KERNEL(gemv_q5_K, decodeQ5_K)
GEMV_KERNEL(gemv_q2_K, decodeQ2_K)
GEMV_KERNEL(gemv_q3_K, decodeQ3_K)
GEMV_KERNEL(gemv_q6_K, decodeQ6_K)
GEMV_KERNEL(gemv_iq4_NL, decodeIQ4_NL)
GEMV_KERNEL(gemv_iq4_XS, decodeIQ4_XS)
GEMV_KERNEL(gemv_mxfp4, decodeMXFP4)
GEMV_KERNEL(gemv_nvfp4, decodeNVFP4)
GEMV_KERNEL(gemv_tq1_0, decodeTQ1_0)
GEMV_KERNEL(gemv_tq2_0, decodeTQ2_0)

/// `q8_0` in the super-block form `gemv_q4_K_blk` takes for `q4_K`: the per-unit kernel above decodes four weights a lane and
/// reads the block's two scale bytes again for every unit, eight times a block. Here four lanes cover a 32-weight block, eight
/// weights each from two contiguous `char4` loads, so a lane reads the scale once for eight weights; eight blocks are in flight
/// across a simdgroup, and two output rows share one set of activation registers.
///
/// Byte-granular loads, as for `q4_K`: a block is 34 bytes and `weightOffset` is whatever survives page rounding, so only
/// `packed_char4` (alignment one) and bytes are legal at every offset a real checkpoint produces. An overhanging pair's second
/// row is clamped to the last real row and its store discarded. Not bit-identical to the per-unit kernel (the accumulation order
/// differs) but equal to fp32 rounding.
#define GEMV_BLOCK_ROWS4                                                            \
    const uint base = (group * ROWS_PER_THREADGROUP + simdgroup) * 4;               \
    if (base >= p.rowCount) { return; }                                             \
    const uint spare = p.rowCount - 1 - base;                                       \
    device const uchar *rows[4];                                                    \
    for (short r = 0; r < 4; ++r) {                                                 \
        rows[r] = weightBytes + p.weightOffset                                      \
            + (ulong)(base + min((uint)r, spare)) * p.rowStride;                    \
    }

#define GEMV_BLOCK_STORE4                                                           \
    for (short r = 0; r < 4; ++r) {                                                 \
        const float total = simd_sum(sumf[r]);                                      \
        const uint row = base + (uint)r;                                            \
        if (lane == 0 && row < p.rowCount) {                                        \
            y[row] = add_residual(total, residual, row, p.hasResidual);             \
        }                                                                           \
    }

/// A four-slot body as a SwiGLU twin: slots 0-1 are two gate rows, slots 2-3 the same two rows of the up weights (buffer 8 at
/// `upWeightOffset`), so each slot runs exactly the arithmetic the plain kernel runs for one row and only the pointers and the
/// store differ. Two output rows a simdgroup; an overhanging second row is clamped and its store discarded, as in the body.
#define GEMV_SWIGLU_ROWS4                                                           \
    const uint base = (group * ROWS_PER_THREADGROUP + simdgroup) * 2;               \
    if (base >= p.rowCount) { return; }                                             \
    const uint spare = p.rowCount - 1 - base;                                       \
    device const uchar *rows[4];                                                    \
    for (short r = 0; r < 2; ++r) {                                                 \
        const ulong at = (ulong)(base + min((uint)r, spare)) * p.rowStride;         \
        rows[r] = weightBytes + p.weightOffset + at;                                \
        rows[r + 2] = upBytes + p.upWeightOffset + at;                              \
    }

#define GEMV_SWIGLU_STORE4                                                          \
    for (short r = 0; r < 2; ++r) {                                                 \
        const float gate = simd_sum(sumf[r]);                                       \
        const float up = simd_sum(sumf[r + 2]);                                     \
        const uint row = base + (uint)r;                                            \
        if (lane == 0 && row < p.rowCount) { STORE_GATED(y[row], gate, up, p.gateActivation) } \
    }

#define GEMV_Q8_BLOCK_BODY GEMV_BLOCK_ROWS4 GEMV_Q8_BLOCK_ACCUMULATE GEMV_BLOCK_STORE4

#define GEMV_Q8_BLOCK_ACCUMULATE                                                    \
    const ushort it = lane % 4, stream = lane / 4;                                  \
    const uint blocks = p.unitsPerRow / 8;                                          \
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                       \
    for (uint ib = stream; ib < blocks; ib += 8) {                                  \
        const uint at = ib * 32 + 8 * it;                                           \
        LOAD_ACTIVATION(at)                                                         \
        for (short r = 0; r < 4; ++r) {                                             \
            device const uchar *b = rows[r] + (ulong)ib * 34;                       \
            const float d = loadHalf(b);                                            \
            const char4 a0 = char4(*(device const packed_char4 *)(b + 2 + 8 * it)); \
            const char4 a1 = char4(*(device const packed_char4 *)(b + 6 + 8 * it)); \
            sumf[r] += d * (dot(float4(a0), y0) + dot(float4(a1), y1));             \
        }                                                                           \
    }

#define LOAD_ACTIVATION(at)                                                         \
    const float4 y0 = *(device const float4 *)(x + (at));                           \
    const float4 y1 = *(device const float4 *)(x + (at) + 4);

kernel void gemv_q8_0_blk(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const float *residual [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    GEMV_Q8_BLOCK_BODY
}

kernel void gemv_q8_0_blk_swiglu(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const uchar *upBytes [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    GEMV_SWIGLU_ROWS4
    GEMV_Q8_BLOCK_ACCUMULATE
    GEMV_SWIGLU_STORE4
}

/// Two positions use independent threadgroups running the same body as the one-position kernel. This deliberately
/// reads weights twice: the optional verify path preserves the decoder's exact accumulation instead of reassociating it.
kernel void gemv2_q8_0_blk(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *activations [[buffer(1)]],
    device float *destination [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const float *residual [[buffer(6)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (tile.y >= 2) { return; }
    const uint group = tile.x;
    device const float *x = activations + (ulong)tile.y * p.columns;
    device float *y = destination + (ulong)tile.y * p.rowCount;
    GEMV_Q8_BLOCK_BODY
}

#undef LOAD_ACTIVATION

/// The normalising twin, as `gemv_q4_K_blk_norm` is `gemv_q4_K_blk`'s: every threadgroup reduces the activation's sum of
/// squares first, then reads each activation through the scale and gain.
#define LOAD_ACTIVATION(at)                                                         \
    const float4 y0 = rms_apply4(*(device const float4 *)(x + (at)),                \
        scale, rms_gain4(gain, (at), p.hasGain));                                   \
    const float4 y1 = rms_apply4(*(device const float4 *)(x + (at) + 4),            \
        scale, rms_gain4(gain, (at) + 4, p.hasGain));

kernel void gemv_q8_0_blk_norm(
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
        rms_total(rms_sum(x, p.columns, tid), lane, simdgroup, partial),
        p.columns, p.epsilon);
    GEMV_Q8_BLOCK_BODY
}

kernel void gemv_q8_0_blk_norm_swiglu(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const float *gain [[buffer(7)]],
    device const uchar *upBytes [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[RMS_SIMDGROUPS];
    const float scale = rms_scale(
        rms_total(rms_sum(x, p.columns, tid), lane, simdgroup, partial),
        p.columns, p.epsilon);
    GEMV_SWIGLU_ROWS4
    GEMV_Q8_BLOCK_ACCUMULATE
    GEMV_SWIGLU_STORE4
}

#undef LOAD_ACTIVATION

/// Super-block `q4_0` GEMV: 4 rows per simdgroup (`32` rows per 8-simdgroup threadgroup), each lane reading
/// one whole 18-byte `q4_0` block (32 weights = 16 nibble bytes + 2-byte fp16 scale) and sharing the 32
/// activation floats + `sumY` across all 4 rows. Measured 88.4 GB/s vs 48.3 GB/s on M3 (1.83x; 95% DRAM roof).
#define GEMV_Q40_BLOCK_BODY GEMV_BLOCK_ROWS4 GEMV_Q40_BLOCK_ACCUMULATE GEMV_BLOCK_STORE4

#define GEMV_Q40_BLOCK_ACCUMULATE                                                   \
    const uint blocks = p.columns / 32;                                             \
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                       \
    for (uint ib = lane; ib < blocks; ib += 32) {                                   \
        const uint at = ib * 32;                                                    \
        LOAD_Q40_ACTIVATION(at)                                                     \
        for (short r = 0; r < 4; ++r) {                                             \
            device const uchar *b = rows[r] + (ulong)ib * 18;                       \
            const float d = loadHalf(b);                                            \
            const uchar4 q0 = load4(b + 2), q1 = load4(b + 6);                      \
            const uchar4 q2 = load4(b + 10), q3 = load4(b + 14);                    \
            float acc = dot(float4(short4(q0 & 0x0F) - 8), yl0)                     \
                      + dot(float4(short4(q1 & 0x0F) - 8), yl1)                     \
                      + dot(float4(short4(q2 & 0x0F) - 8), yl2)                     \
                      + dot(float4(short4(q3 & 0x0F) - 8), yl3)                     \
                      + dot(float4(short4(q0 >> 4) - 8), yh0)                       \
                      + dot(float4(short4(q1 >> 4) - 8), yh1)                       \
                      + dot(float4(short4(q2 >> 4) - 8), yh2)                       \
                      + dot(float4(short4(q3 >> 4) - 8), yh3);                      \
            sumf[r] += d * acc;                                                     \
        }                                                                           \
    }

#define LOAD_Q40_ACTIVATION(at)                                                     \
    const float4 yl0 = *(device const float4 *)(x + (at) + 0);                      \
    const float4 yl1 = *(device const float4 *)(x + (at) + 4);                      \
    const float4 yl2 = *(device const float4 *)(x + (at) + 8);                      \
    const float4 yl3 = *(device const float4 *)(x + (at) + 12);                     \
    const float4 yh0 = *(device const float4 *)(x + (at) + 16);                     \
    const float4 yh1 = *(device const float4 *)(x + (at) + 20);                     \
    const float4 yh2 = *(device const float4 *)(x + (at) + 24);                     \
    const float4 yh3 = *(device const float4 *)(x + (at) + 28);

kernel void gemv_q4_0_blk(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const float *residual [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    GEMV_Q40_BLOCK_BODY
}

kernel void gemv_q4_0_blk_swiglu(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const uchar *upBytes [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    GEMV_SWIGLU_ROWS4
    GEMV_Q40_BLOCK_ACCUMULATE
    GEMV_SWIGLU_STORE4
}

kernel void gemv2_q4_0_blk(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *activations [[buffer(1)]],
    device float *destination [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const float *residual [[buffer(6)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (tile.y >= 2) { return; }
    const uint group = tile.x;
    device const float *x = activations + (ulong)tile.y * p.columns;
    device float *y = destination + (ulong)tile.y * p.rowCount;
    GEMV_Q40_BLOCK_BODY
}

#undef LOAD_Q40_ACTIVATION

#define LOAD_Q40_ACTIVATION(at)                                                     \
    const float4 yl0 = rms_apply4(*(device const float4 *)(x + (at) + 0),           \
        scale, rms_gain4(gain, (at) + 0, p.hasGain));                               \
    const float4 yl1 = rms_apply4(*(device const float4 *)(x + (at) + 4),           \
        scale, rms_gain4(gain, (at) + 4, p.hasGain));                               \
    const float4 yl2 = rms_apply4(*(device const float4 *)(x + (at) + 8),           \
        scale, rms_gain4(gain, (at) + 8, p.hasGain));                               \
    const float4 yl3 = rms_apply4(*(device const float4 *)(x + (at) + 12),          \
        scale, rms_gain4(gain, (at) + 12, p.hasGain));                              \
    const float4 yh0 = rms_apply4(*(device const float4 *)(x + (at) + 16),          \
        scale, rms_gain4(gain, (at) + 16, p.hasGain));                              \
    const float4 yh1 = rms_apply4(*(device const float4 *)(x + (at) + 20),          \
        scale, rms_gain4(gain, (at) + 20, p.hasGain));                              \
    const float4 yh2 = rms_apply4(*(device const float4 *)(x + (at) + 24),          \
        scale, rms_gain4(gain, (at) + 24, p.hasGain));                              \
    const float4 yh3 = rms_apply4(*(device const float4 *)(x + (at) + 28),          \
        scale, rms_gain4(gain, (at) + 28, p.hasGain));

kernel void gemv_q4_0_blk_norm(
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
        rms_total(rms_sum(x, p.columns, tid), lane, simdgroup, partial),
        p.columns, p.epsilon);
    GEMV_Q40_BLOCK_BODY
}

kernel void gemv_q4_0_blk_norm_swiglu(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const float *gain [[buffer(7)]],
    device const uchar *upBytes [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[RMS_SIMDGROUPS];
    const float scale = rms_scale(
        rms_total(rms_sum(x, p.columns, tid), lane, simdgroup, partial),
        p.columns, p.epsilon);
    GEMV_SWIGLU_ROWS4
    GEMV_Q40_BLOCK_ACCUMULATE
    GEMV_SWIGLU_STORE4
}

#undef LOAD_Q40_ACTIVATION

GEMV_NORM_KERNEL(gemv_q4_0_norm, decodeQ4_0)
GEMV_NORM_KERNEL(gemv_q4_1_norm, decodeQ4_1)
GEMV_NORM_KERNEL(gemv_q5_0_norm, decodeQ5_0)
GEMV_NORM_KERNEL(gemv_q5_1_norm, decodeQ5_1)
GEMV_NORM_KERNEL(gemv_q8_0_norm, decodeQ8_0)
GEMV_NORM_KERNEL(gemv_q4_K_norm, decodeQ4_K)
GEMV_NORM_KERNEL(gemv_q5_K_norm, decodeQ5_K)
GEMV_NORM_KERNEL(gemv_q2_K_norm, decodeQ2_K)
GEMV_NORM_KERNEL(gemv_q3_K_norm, decodeQ3_K)
GEMV_NORM_KERNEL(gemv_q6_K_norm, decodeQ6_K)
GEMV_NORM_KERNEL(gemv_iq4_NL_norm, decodeIQ4_NL)
GEMV_NORM_KERNEL(gemv_iq4_XS_norm, decodeIQ4_XS)
GEMV_NORM_KERNEL(gemv_mxfp4_norm, decodeMXFP4)
GEMV_NORM_KERNEL(gemv_nvfp4_norm, decodeNVFP4)
GEMV_NORM_KERNEL(gemv_tq1_0_norm, decodeTQ1_0)
GEMV_NORM_KERNEL(gemv_tq2_0_norm, decodeTQ2_0)

GEMV_NORM_STAGED_KERNEL(gemv_q4_0_norm_staged, decodeQ4_0)
GEMV_NORM_STAGED_KERNEL(gemv_q4_1_norm_staged, decodeQ4_1)
GEMV_NORM_STAGED_KERNEL(gemv_q5_0_norm_staged, decodeQ5_0)
GEMV_NORM_STAGED_KERNEL(gemv_q5_1_norm_staged, decodeQ5_1)
GEMV_NORM_STAGED_KERNEL(gemv_q4_K_norm_staged, decodeQ4_K)
GEMV_NORM_STAGED_KERNEL(gemv_q5_K_norm_staged, decodeQ5_K)
GEMV_NORM_STAGED_KERNEL(gemv_q6_K_norm_staged, decodeQ6_K)

DEQUANTISE_KERNEL(dequantise_q4_0, decodeQ4_0)
DEQUANTISE_KERNEL(dequantise_q4_1, decodeQ4_1)
DEQUANTISE_KERNEL(dequantise_q5_0, decodeQ5_0)
DEQUANTISE_KERNEL(dequantise_q5_1, decodeQ5_1)
DEQUANTISE_KERNEL(dequantise_q8_0, decodeQ8_0)
DEQUANTISE_KERNEL(dequantise_q4_K, decodeQ4_K)
DEQUANTISE_KERNEL(dequantise_q5_K, decodeQ5_K)
DEQUANTISE_KERNEL(dequantise_q2_K, decodeQ2_K)
DEQUANTISE_KERNEL(dequantise_q3_K, decodeQ3_K)
DEQUANTISE_KERNEL(dequantise_q6_K, decodeQ6_K)
DEQUANTISE_KERNEL(dequantise_iq4_NL, decodeIQ4_NL)
DEQUANTISE_KERNEL(dequantise_iq4_XS, decodeIQ4_XS)
DEQUANTISE_KERNEL(dequantise_mxfp4, decodeMXFP4)
DEQUANTISE_KERNEL(dequantise_nvfp4, decodeNVFP4)
DEQUANTISE_KERNEL(dequantise_tq1_0, decodeTQ1_0)
DEQUANTISE_KERNEL(dequantise_tq2_0, decodeTQ2_0)

/// Fast simdgroup-per-superblock Q6_K -> FP16 dequantizer (`1` simdgroup = `1` 256-weight superblock,
/// `8` simdgroups / `256` threads per TG). Each lane emits two contiguous `half4` vectors into `out`
/// for transient MPS prefill weight scratch, achieving near-DRAM-roof dequantisation (~0.5 ms per 50M-weight matrix).
kernel void dequantise_q6_K_blk_f16(
    device const uchar *weightBytes [[buffer(0)]],
    device half *out [[buffer(1)]],
    constant DequantiseParams &p [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint blk = gid * 8u + sg;
    if (blk >= p.unitCount) { return; }
    device const uchar *b = weightBytes + p.weightOffset + (ulong)blk * 210ul;
    const float d = loadHalf(b + 208u);
    const uint part = lane >> 4u;
    const uint hiNib = (lane >> 3u) & 1u;
    const uint l4 = (lane & 7u) * 4u;
    const uint is = part * 8u + hiNib * 4u + (l4 >> 4u);
    const float s0 = d * (float)signedByte(b[192u + is]);
    const float s1 = d * (float)signedByte(b[192u + is + 2u]);
    const uchar4 q1 = load4(b + part * 64u + l4);
    const uchar4 q2 = load4(b + part * 64u + 32u + l4);
    const uchar4 qh = load4(b + 128u + part * 32u + l4);
    half4 w0, w1;
    if (hiNib == 0u) {
        w0 = half4(float4(int4((q1 & 0x0Fu) | ((qh & 0x03u) << 4u)) - 32) * s0);
        w1 = half4(float4(int4((q2 & 0x0Fu) | ((qh & 0x0Cu) << 2u)) - 32) * s1);
    } else {
        w0 = half4(float4(int4((q1 >> 4u) | (qh & 0x30u)) - 32) * s0);
        w1 = half4(float4(int4((q2 >> 4u) | ((qh & 0xC0u) >> 2u)) - 32) * s1);
    }
    device half *dst = out + (ulong)blk * 256ul + part * 128ul + hiNib * 64ul + l4;
    *(device half4 *)(dst) = w0;
    *(device half4 *)(dst + 32u) = w1;
}

DEQUANTISE_HALF_KERNEL(dequantise_half_q4_0, decodeQ4_0)
DEQUANTISE_HALF_KERNEL(dequantise_half_q4_1, decodeQ4_1)
DEQUANTISE_HALF_KERNEL(dequantise_half_q5_0, decodeQ5_0)
DEQUANTISE_HALF_KERNEL(dequantise_half_q5_1, decodeQ5_1)
DEQUANTISE_HALF_KERNEL(dequantise_half_q8_0, decodeQ8_0)
DEQUANTISE_HALF_KERNEL(dequantise_half_q4_K, decodeQ4_K)
DEQUANTISE_HALF_KERNEL(dequantise_half_q5_K, decodeQ5_K)
DEQUANTISE_HALF_KERNEL(dequantise_half_q2_K, decodeQ2_K)
DEQUANTISE_HALF_KERNEL(dequantise_half_q3_K, decodeQ3_K)
DEQUANTISE_HALF_KERNEL(dequantise_half_q6_K, decodeQ6_K)
DEQUANTISE_HALF_KERNEL(dequantise_half_iq4_NL, decodeIQ4_NL)
DEQUANTISE_HALF_KERNEL(dequantise_half_iq4_XS, decodeIQ4_XS)
DEQUANTISE_HALF_KERNEL(dequantise_half_mxfp4, decodeMXFP4)
DEQUANTISE_HALF_KERNEL(dequantise_half_nvfp4, decodeNVFP4)
DEQUANTISE_HALF_KERNEL(dequantise_half_tq1_0, decodeTQ1_0)
DEQUANTISE_HALF_KERNEL(dequantise_half_tq2_0, decodeTQ2_0)

/// 4 rows at 4-bit, 1 at 8-bit (measured, not reasoned): 4 rows takes 4-bit MLX decode from 38.0 to 62.8 GB/s (the M1's ~62.9 GB/s roof); at 8-bit it's a loss, 64.3 to 63.6. See `GPURoof mlx`.
#define MLX4_ROWS_PER_SIMDGROUP 4
#define MLX8_ROWS_PER_SIMDGROUP 1

/// Row index is clamped, not guarded: an overhanging threadgroup must still read only bytes the matrix owns -- rereading row `rowCount - 1` is harmless, reading past the tensor is a fault. `spare` >= 0 because `base < rowCount` is the caller's guard.
template <int R>
struct MLXRowBases {
    device const uchar *row[R];
    uint groupBase[R];
};

template <int R>
inline MLXRowBases<R> mlx_row_bases(device const uchar *weightBytes,
                                    constant GEMVParams &p, uint base) {
    MLXRowBases<R> bases;
    const uint spare = p.rowCount - 1 - base;
    for (short r = 0; r < R; ++r) {
        const uint row = base + min((uint)r, spare);
        bases.row[r] = weightBytes + p.weightOffset + (ulong)row * p.rowStride;
        bases.groupBase[r] = row * p.groupsPerRow;
    }
    return bases;
}

#define GEMV_MLX_KERNEL(name, decoder, R)                                           \
    kernel void name(                                                               \
        device const uchar *weightBytes [[buffer(0)]],                              \
        device const float *x [[buffer(1)]],                                        \
        device float *y [[buffer(2)]],                                              \
        constant GEMVParams &p [[buffer(3)]],                                       \
        device const uchar *scales [[buffer(4)]],                                   \
        device const uchar *biases [[buffer(5)]],                                   \
        device const float *residual [[buffer(6)]],                                 \
        uint group [[threadgroup_position_in_grid]],                                \
        uint simdgroup [[simdgroup_index_in_threadgroup]],                          \
        uint lane [[thread_index_in_simdgroup]]) {                                  \
        const uint base = (group * ROWS_PER_THREADGROUP + simdgroup) * (R);         \
        if (base >= p.rowCount) { return; }                                         \
        const MLXRowBases<R> bases = mlx_row_bases<R>(weightBytes, p, base);        \
        DotSink sinks[R];                                                           \
        for (short r = 0; r < (R); ++r) { sinks[r] = DotSink{x, 0.0f}; }            \
        for (uint u = lane; u < p.unitsPerRow; u += 32) {                           \
            for (short r = 0; r < (R); ++r) {                                       \
                decoder(bases.row[r], scales, biases, bases.groupBase[r],           \
                        p.groupSize, u, sinks[r]);                                  \
            }                                                                       \
        }                                                                           \
        for (short r = 0; r < (R); ++r) {                                           \
            const float total = simd_sum(sinks[r].total);                           \
            const uint row = base + (uint)r;                                        \
            if (lane == 0 && row < p.rowCount) {                                    \
                y[row] = add_residual(total, residual, row, p.hasResidual);         \
            }                                                                       \
        }                                                                           \
    }

/// buffer(7)=gain here (after the sibling planes and residual) so every GEMV in this module uses the same index for the same thing.
/// 256 threads only: 128 threads/4 simdgroups measured faster (1.56x vs 1.47x) but `rms_total` folds `RMS_SIMDGROUPS` partials in index order, so a different width computes a different normalisation -- this file's whole claim is the fold changes no bit.
#define GEMV_MLX_NORM_KERNEL(name, decoder, R)                                      \
    kernel void name(                                                               \
        device const uchar *weightBytes [[buffer(0)]],                              \
        device const float *x [[buffer(1)]],                                        \
        device float *y [[buffer(2)]],                                              \
        constant GEMVParams &p [[buffer(3)]],                                       \
        device const uchar *scales [[buffer(4)]],                                   \
        device const uchar *biases [[buffer(5)]],                                   \
        device const float *residual [[buffer(6)]],                                 \
        device const float *gain [[buffer(7)]],                                     \
        uint group [[threadgroup_position_in_grid]],                                \
        uint tid [[thread_index_in_threadgroup]],                                   \
        uint simdgroup [[simdgroup_index_in_threadgroup]],                          \
        uint lane [[thread_index_in_simdgroup]]) {                                  \
        threadgroup float partial[RMS_SIMDGROUPS];                                  \
        const float scale = rms_scale(                                              \
            rms_total(rms_sum(x, p.columns, tid), lane, simdgroup, partial),        \
            p.columns, p.epsilon);                                                  \
        const uint base = (group * ROWS_PER_THREADGROUP + simdgroup) * (R);         \
        if (base >= p.rowCount) { return; }                                         \
        const MLXRowBases<R> bases = mlx_row_bases<R>(weightBytes, p, base);        \
        NormDotSink sinks[R];                                                       \
        for (short r = 0; r < (R); ++r) {                                           \
            sinks[r] = NormDotSink{x, gain, scale, p.hasGain, 0.0f};                \
        }                                                                           \
        for (uint u = lane; u < p.unitsPerRow; u += 32) {                           \
            for (short r = 0; r < (R); ++r) {                                       \
                decoder(bases.row[r], scales, biases, bases.groupBase[r],           \
                        p.groupSize, u, sinks[r]);                                  \
            }                                                                       \
        }                                                                           \
        for (short r = 0; r < (R); ++r) {                                           \
            const float total = simd_sum(sinks[r].total);                           \
            const uint row = base + (uint)r;                                        \
            if (lane == 0 && row < p.rowCount) {                                    \
                y[row] = add_residual(total, residual, row, p.hasResidual);         \
            }                                                                       \
        }                                                                           \
    }

#define DEQUANTISE_MLX_KERNEL(name, decoder)                                        \
    kernel void name(                                                               \
        device const uchar *weightBytes [[buffer(0)]],                              \
        device float *out [[buffer(1)]],                                            \
        constant DequantiseParams &p [[buffer(2)]],                                 \
        device const uchar *scales [[buffer(3)]],                                   \
        device const uchar *biases [[buffer(4)]],                                   \
        uint unit [[thread_position_in_grid]]) {                                    \
        if (unit >= p.unitCount) { return; }                                        \
        StoreSink sink{out};                                                        \
        decoder(weightBytes + p.weightOffset, scales, biases, 0, p.groupSize, unit, \
                sink);                                                              \
    }

#define DEQUANTISE_MLX_HALF_KERNEL(name, decoder)                                   \
    kernel void name(                                                               \
        device const uchar *weightBytes [[buffer(0)]],                              \
        device half *out [[buffer(1)]],                                             \
        constant DequantiseParams &p [[buffer(2)]],                                 \
        device const uchar *scales [[buffer(3)]],                                   \
        device const uchar *biases [[buffer(4)]],                                   \
        uint unit [[thread_position_in_grid]]) {                                    \
        if (unit >= p.unitCount) { return; }                                        \
        HalfStoreSink sink{out};                                                    \
        decoder(weightBytes + p.weightOffset, scales, biases, 0, p.groupSize, unit, \
                sink);                                                              \
    }

GEMV_MLX_KERNEL(gemv_mlx4, decodeMLX4, MLX4_ROWS_PER_SIMDGROUP)
GEMV_MLX_KERNEL(gemv_mlx8, decodeMLX8, MLX8_ROWS_PER_SIMDGROUP)
GEMV_MLX_NORM_KERNEL(gemv_mlx4_norm, decodeMLX4, MLX4_ROWS_PER_SIMDGROUP)
GEMV_MLX_NORM_KERNEL(gemv_mlx8_norm, decodeMLX8, MLX8_ROWS_PER_SIMDGROUP)

/// Kept as a live control for `MLX4_ROWS_PER_SIMDGROUP`: the isolated sweep favouring 4 rows used a 4864-row shape (1.79x); a decode step's own 128-row projection loses at 4 rows (0.72x) rather than wins, so `MetalKernel` puts the real question to a compiled region instead of trusting the isolated number.
GEMV_MLX_KERNEL(gemv_mlx4_r1, decodeMLX4, 1)
GEMV_MLX_NORM_KERNEL(gemv_mlx4_r1_norm, decodeMLX4, 1)

/// `q4_K` as a super-block decomposition, which is the shape llama.cpp's
/// `kernel_mul_mv_q4_K_f32` has and this engine's per-unit decoder does not.
///
/// **Why a whole kernel and not another decoder.** The `decodeX(row, unit,
/// sink)` contract is one lane, four bytes, no state carried between units —
/// and that is exactly what forces a K-quant lane to re-derive its
/// super-block's scale pair for every four bytes it reads. Four things have to
/// move together, which is why the earlier sixteen-byte-unit experiment moved
/// one of them and lost:
///
///   1. Eight lanes own a super-block and four are in flight per simdgroup
///      (`lane / 8`, block stride four), so there are four independent weight
///      streams to cover DRAM latency instead of one.
///   2. The activation is loaded once into registers — thirty-two floats a
///      lane — and every multiply below reads a register. The per-unit form
///      re-reads through `x` on each `emit4`.
///   3. The scale pair is derived once per super-block rather than once per
///      four bytes: the same six byte loads, paid a quarter as often.
///   4. The minimum is hoisted. A sub-block's `m` is constant, so
///      `sum (d*sc*q - dmin*m)*x` is `d*sc*sum(q*x) - dmin*m*sum(x)`, and the
///      whole correction becomes four fused multiplies per super-block instead
///      of a subtract on each of thirty-two weights.
///
/// Sixteen `float4` accumulation chains against the per-unit form's one scalar,
/// which cannot issue faster than its own FMA latency.
///
/// **Byte loads, where llama.cpp uses aligned `uint16` ones.** Its blocks sit
/// in an aligned allocation; ours start at `weightOffset + row * rowStride`
/// and `weightOffset` is whatever survives page rounding, so only
/// `packed_uchar4` (alignment one) is legal at every offset a real checkpoint
/// produces. The amortisation is the win; the load width is not available.
///
/// **Two rows a simdgroup, sharing one set of activation registers.** This
/// was refused twice on measurements that turned out to be the ruler's:
/// `GPURoof variants` once bound offset 0 for every arm and run, and at
/// 8960x1536 that is 97% of the 8 MB system level cache — the numbers it
/// printed there were the cache's. Under seated cold copies, interleaved
/// minima and marginal rates, the two-row form wins at *every* shape,
/// including the 256-row one where it had appeared to lose:
///
///     shape              bare read   one row   two rows
///     8960x1536 gate/up     58.7       46.3      50.4
///     1536x8960 down        57.7       53.0      59.7
///     151936x1536 head      ~59        45.6      50.3
///     1536x1536 q/o         ~60        46.1      50.2
///     256x1536 k/v          ~60        33.3      42.3
///
/// So it needs no row-count threshold. The sixteen-lane redesign that would
/// have restored full occupancy (`gemv_q4_K_pair` in `GPURoof/Variants.swift`)
/// was priced against this and loses everywhere — the register pressure this
/// kernel carries is evidently cheaper than giving up the sixteen-byte lane.
///
/// An overhanging pair's second row is clamped to the last real row and its
/// store discarded, per `mlx_row_bases`' doctrine: rereading a real row is
/// harmless, reading past the tensor is a fault.
///
/// Not bit-identical to the kernel it replaces — the minimum hoist is an
/// algebraic refactor and the accumulation order differs — but equal to fp32
/// rounding: 8.0e-07 against the largest row at 512x1536.
#define GEMV_Q4K_BLOCK_BODY GEMV_BLOCK_ROWS2 GEMV_Q4K_BLOCK_ACCUMULATE GEMV_BLOCK_STORE2

#define GEMV_BLOCK_ROWS2                                                            \
    const uint base = (group * ROWS_PER_THREADGROUP + simdgroup) * 2;               \
    if (base >= p.rowCount) { return; }                                             \
    const uint spare = p.rowCount - 1 - base;                                       \
    device const uchar *rows[2];                                                    \
    for (short r = 0; r < 2; ++r) {                                                 \
        rows[r] = weightBytes + p.weightOffset                                      \
            + (ulong)(base + min((uint)r, spare)) * p.rowStride;                    \
    }

#define GEMV_BLOCK_STORE2                                                           \
    for (short r = 0; r < 2; ++r) {                                                 \
        const float total = simd_sum(sumf[r]);                                      \
        const uint row = base + (uint)r;                                            \
        if (lane == 0 && row < p.rowCount) {                                        \
            y[row] = add_residual(total, residual, row, p.hasResidual);             \
        }                                                                           \
    }

/// The two-slot body as a SwiGLU twin: slot 0 is the gate row, slot 1 the same row of the up weights, one output row a
/// simdgroup. Same contract as `GEMV_SWIGLU_ROWS4`.
#define GEMV_SWIGLU_ROWS2                                                           \
    const uint base = group * ROWS_PER_THREADGROUP + simdgroup;                     \
    if (base >= p.rowCount) { return; }                                             \
    device const uchar *rows[2];                                                    \
    rows[0] = weightBytes + p.weightOffset + (ulong)base * p.rowStride;             \
    rows[1] = upBytes + p.upWeightOffset + (ulong)base * p.rowStride;

#define GEMV_SWIGLU_STORE2                                                          \
    {                                                                               \
        const float gate = simd_sum(sumf[0]);                                       \
        const float up = simd_sum(sumf[1]);                                         \
        if (lane == 0) { STORE_GATED(y[base], gate, up, p.gateActivation) } \
    }

#define GEMV_Q4K_BLOCK_ACCUMULATE                                                   \
    const ushort stream = lane / 8;                                                 \
    const ushort it = lane % 8, iq = it / 4, ir = it % 4;                           \
    const uint blocks = p.unitsPerRow / 32;                                         \
    float sumf[2] = {0.0f, 0.0f};                                                   \
    for (uint ib = stream; ib < blocks; ib += 4) {                                  \
        const uint at = ib * 256 + 64 * iq + 8 * ir;                                \
        LOAD_ACTIVATION(at)                                                         \
        const float sumy0 = dot(yl0, 1.0f) + dot(yl1, 1.0f);                        \
        const float sumy1 = dot(yl2, 1.0f) + dot(yl3, 1.0f);                        \
        const float sumy2 = dot(yh0, 1.0f) + dot(yh1, 1.0f);                        \
        const float sumy3 = dot(yh2, 1.0f) + dot(yh3, 1.0f);                        \
        for (short r = 0; r < 2; ++r) {                                             \
            device const uchar *b = rows[r] + (ulong)ib * 144;                      \
            const float d = loadHalf(b), dmin = loadHalf(b + 2);                    \
            device const uchar *sc = b + 4 + 2 * iq;                                \
            const uchar s0 = sc[0], s1 = sc[1], s4 = sc[4];                         \
            const uchar s5 = sc[5], s8 = sc[8], s9 = sc[9];                         \
            const float scale0 = (float)(s0 & 0x3F), scale1 = (float)(s1 & 0x3F);   \
            const float min0 = (float)(s4 & 0x3F), min1 = (float)(s5 & 0x3F);       \
            const float scale2 = (float)((s8 & 0x0F) | ((s0 & 0xC0) >> 2));         \
            const float scale3 = (float)((s9 & 0x0F) | ((s1 & 0xC0) >> 2));         \
            const float min2 = (float)((s8 >> 4) | ((s4 & 0xC0) >> 2));             \
            const float min3 = (float)((s9 >> 4) | ((s5 & 0xC0) >> 2));             \
            device const uchar *q = b + 16 + 32 * iq + 8 * ir;                      \
            const uchar4 a0 = load4(q), a1 = load4(q + 4);                          \
            const uchar4 c0 = load4(q + 64), c1 = load4(q + 68);                    \
            float4 lo = float4(a0 & 0x0F) * yl0;                                    \
            lo = fma(float4(a1 & 0x0F), yl1, lo);                                   \
            float4 hi = float4(a0 >> 4) * yl2;                                      \
            hi = fma(float4(a1 >> 4), yl3, hi);                                     \
            float4 lo2 = float4(c0 & 0x0F) * yh0;                                   \
            lo2 = fma(float4(c1 & 0x0F), yh1, lo2);                                 \
            float4 hi2 = float4(c0 >> 4) * yh2;                                     \
            hi2 = fma(float4(c1 >> 4), yh3, hi2);                                   \
            sumf[r] += d * (dot(lo, 1.0f) * scale0 + dot(hi, 1.0f) * scale1         \
                            + dot(lo2, 1.0f) * scale2 + dot(hi2, 1.0f) * scale3)    \
                - dmin * (sumy0 * min0 + sumy1 * min1                               \
                          + sumy2 * min2 + sumy3 * min3);                           \
        }                                                                           \
    }

/// The plain activation read: eight `float4`s straight from `x`.
#define LOAD_ACTIVATION(at)                                                         \
    const float4 yl0 = *(device const float4 *)(x + (at) + 0);                      \
    const float4 yl1 = *(device const float4 *)(x + (at) + 4);                      \
    const float4 yl2 = *(device const float4 *)(x + (at) + 32);                     \
    const float4 yl3 = *(device const float4 *)(x + (at) + 36);                     \
    const float4 yh0 = *(device const float4 *)(x + (at) + 128);                    \
    const float4 yh1 = *(device const float4 *)(x + (at) + 132);                    \
    const float4 yh2 = *(device const float4 *)(x + (at) + 160);                    \
    const float4 yh3 = *(device const float4 *)(x + (at) + 164);

kernel void gemv_q4_K_blk(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const float *residual [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    GEMV_Q4K_BLOCK_BODY
}

kernel void gemv_q4_K_blk_swiglu(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const uchar *upBytes [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    GEMV_SWIGLU_ROWS2
    GEMV_Q4K_BLOCK_ACCUMULATE
    GEMV_SWIGLU_STORE2
}

#undef LOAD_ACTIVATION

/// The normalising twin. Never dispatched today — ``MetalKernel/normalisingFoldPays``
/// is false for `q4_K`, so a `q4_K` projection keeps its normalisation as its
/// own launch — but the plain-to-twin relation is total by construction and
/// tested as such, and a packing that acquired the fold later would need this
/// to exist rather than to be written then.
#define LOAD_ACTIVATION(at)                                                         \
    const float4 yl0 = rms_apply4(*(device const float4 *)(x + (at) + 0),           \
        scale, rms_gain4(gain, (at) + 0, p.hasGain));                               \
    const float4 yl1 = rms_apply4(*(device const float4 *)(x + (at) + 4),           \
        scale, rms_gain4(gain, (at) + 4, p.hasGain));                               \
    const float4 yl2 = rms_apply4(*(device const float4 *)(x + (at) + 32),          \
        scale, rms_gain4(gain, (at) + 32, p.hasGain));                              \
    const float4 yl3 = rms_apply4(*(device const float4 *)(x + (at) + 36),          \
        scale, rms_gain4(gain, (at) + 36, p.hasGain));                              \
    const float4 yh0 = rms_apply4(*(device const float4 *)(x + (at) + 128),         \
        scale, rms_gain4(gain, (at) + 128, p.hasGain));                             \
    const float4 yh1 = rms_apply4(*(device const float4 *)(x + (at) + 132),         \
        scale, rms_gain4(gain, (at) + 132, p.hasGain));                             \
    const float4 yh2 = rms_apply4(*(device const float4 *)(x + (at) + 160),         \
        scale, rms_gain4(gain, (at) + 160, p.hasGain));                             \
    const float4 yh3 = rms_apply4(*(device const float4 *)(x + (at) + 164),         \
        scale, rms_gain4(gain, (at) + 164, p.hasGain));

kernel void gemv_q4_K_blk_norm(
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
        rms_total(rms_sum(x, p.columns, tid), lane, simdgroup, partial),
        p.columns, p.epsilon);
    GEMV_Q4K_BLOCK_BODY
}

kernel void gemv_q4_K_blk_norm_swiglu(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const float *gain [[buffer(7)]],
    device const uchar *upBytes [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[RMS_SIMDGROUPS];
    const float scale = rms_scale(
        rms_total(rms_sum(x, p.columns, tid), lane, simdgroup, partial),
        p.columns, p.epsilon);
    GEMV_SWIGLU_ROWS2
    GEMV_Q4K_BLOCK_ACCUMULATE
    GEMV_SWIGLU_STORE2
}

#undef LOAD_ACTIVATION

/// `q5_K` in the `q4_K` super-block shape: the same lane geometry and scale decoding (a 176-byte block is the 144-byte one with a 32-byte fifth-bit plane after the scales), the nibbles read where the plane has moved them to, and sixteen added to a weight whose plane bit is set. Measured in the Qwen3.5-2B decode step, the per-unit `gemv_q5_K` it replaces reached 81 GB/s of a 186 GB/s streaming roof over its 36 launches (2.56 ms of 16.4), where the `q4_K` and `q6_K` super-block kernels beside it reach 126 and 147.
/// The plane byte for weight `o` of a 32-weight half is byte `o`, and pair `p`'s low and high halves use bits `2p` and `2p + 1`; a lane covers pairs `iq` and `iq + 2`. Shifting `qh` once by `2 * iq` puts the four high bits at positions 0, 1, 4, 5 so each merges into its nibble by integer OR before the `float4` conversion.

#define LOAD_ACTIVATION(at)                                                         \
    const float4 yl0 = *(device const float4 *)(x + (at) + 0);                      \
    const float4 yl1 = *(device const float4 *)(x + (at) + 4);                      \
    const float4 yl2 = *(device const float4 *)(x + (at) + 32);                     \
    const float4 yl3 = *(device const float4 *)(x + (at) + 36);                     \
    const float4 yh0 = *(device const float4 *)(x + (at) + 128);                    \
    const float4 yh1 = *(device const float4 *)(x + (at) + 132);                    \
    const float4 yh2 = *(device const float4 *)(x + (at) + 160);                    \
    const float4 yh3 = *(device const float4 *)(x + (at) + 164);

#define GEMV_Q5K_BLOCK_ACCUMULATE \
    const ushort stream = lane / 8; \
    const ushort it = lane % 8, iq = it / 4, ir = it % 4; \
    const uint blocks = p.unitsPerRow / 32; \
    const uchar shift = (uchar)(2 * iq); \
    float sumf[2] = {0.0f, 0.0f}; \
    for (uint ib = stream; ib < blocks; ib += 4) { \
        const uint at = ib * 256 + 64 * iq + 8 * ir; \
        LOAD_ACTIVATION(at) \
        const float sumy0 = dot(yl0, 1.0f) + dot(yl1, 1.0f); \
        const float sumy1 = dot(yl2, 1.0f) + dot(yl3, 1.0f); \
        const float sumy2 = dot(yh0, 1.0f) + dot(yh1, 1.0f); \
        const float sumy3 = dot(yh2, 1.0f) + dot(yh3, 1.0f); \
        for (short r = 0; r < 2; ++r) { \
            device const uchar *b = rows[r] + (ulong)ib * 176; \
            const float d = loadHalf(b), dmin = loadHalf(b + 2); \
            device const uchar *sc = b + 4 + 2 * iq; \
            const uchar s0 = sc[0], s1 = sc[1], s4 = sc[4]; \
            const uchar s5 = sc[5], s8 = sc[8], s9 = sc[9]; \
            const float scale0 = (float)(s0 & 0x3F), scale1 = (float)(s1 & 0x3F); \
            const float min0 = (float)(s4 & 0x3F), min1 = (float)(s5 & 0x3F); \
            const float scale2 = (float)((s8 & 0x0F) | ((s0 & 0xC0) >> 2)); \
            const float scale3 = (float)((s9 & 0x0F) | ((s1 & 0xC0) >> 2)); \
            const float min2 = (float)((s8 >> 4) | ((s4 & 0xC0) >> 2)); \
            const float min3 = (float)((s9 >> 4) | ((s5 & 0xC0) >> 2)); \
            device const uchar *q = b + 48 + 32 * iq + 8 * ir; \
            const uchar4 a0 = load4(q), a1 = load4(q + 4); \
            const uchar4 c0 = load4(q + 64), c1 = load4(q + 68); \
            const uchar4 sh0 = load4(b + 16 + 8 * ir) >> shift; \
            const uchar4 sh1 = load4(b + 20 + 8 * ir) >> shift; \
            float4 t = float4((a0 & 0x0F) | ((sh0 & 0x01) << 4)) * yl0; \
            t = fma(float4((a1 & 0x0F) | ((sh1 & 0x01) << 4)), yl1, t); \
            float acc = dot(t, 1.0f) * scale0; \
            t = float4((a0 >> 4) | ((sh0 & 0x02) << 3)) * yl2; \
            t = fma(float4((a1 >> 4) | ((sh1 & 0x02) << 3)), yl3, t); \
            acc = fma(dot(t, 1.0f), scale1, acc); \
            t = float4((c0 & 0x0F) | (sh0 & 0x10)) * yh0; \
            t = fma(float4((c1 & 0x0F) | (sh1 & 0x10)), yh1, t); \
            acc = fma(dot(t, 1.0f), scale2, acc); \
            t = float4((c0 >> 4) | ((sh0 & 0x20) >> 1)) * yh2; \
            t = fma(float4((c1 >> 4) | ((sh1 & 0x20) >> 1)), yh3, t); \
            acc = fma(dot(t, 1.0f), scale3, acc); \
            sumf[r] += d * acc - dmin * (sumy0 * min0 + sumy1 * min1 + sumy2 * min2 + sumy3 * min3); \
        } \
    }

#define GEMV_Q5K_BLOCK_BODY \
    GEMV_BLOCK_ROWS2 \
    GEMV_Q5K_BLOCK_ACCUMULATE \
    GEMV_BLOCK_STORE2

kernel void gemv_q5_K_blk(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const float *residual [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    GEMV_Q5K_BLOCK_BODY
}

kernel void gemv_q5_K_blk_swiglu(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const uchar *upBytes [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    GEMV_SWIGLU_ROWS2
    GEMV_Q5K_BLOCK_ACCUMULATE
    GEMV_SWIGLU_STORE2
}

#undef LOAD_ACTIVATION

#define LOAD_ACTIVATION(at)                                                         \
    const float4 yl0 = rms_apply4(*(device const float4 *)(x + (at) + 0),           \
        scale, rms_gain4(gain, (at) + 0, p.hasGain));                               \
    const float4 yl1 = rms_apply4(*(device const float4 *)(x + (at) + 4),           \
        scale, rms_gain4(gain, (at) + 4, p.hasGain));                               \
    const float4 yl2 = rms_apply4(*(device const float4 *)(x + (at) + 32),          \
        scale, rms_gain4(gain, (at) + 32, p.hasGain));                              \
    const float4 yl3 = rms_apply4(*(device const float4 *)(x + (at) + 36),          \
        scale, rms_gain4(gain, (at) + 36, p.hasGain));                              \
    const float4 yh0 = rms_apply4(*(device const float4 *)(x + (at) + 128),         \
        scale, rms_gain4(gain, (at) + 128, p.hasGain));                             \
    const float4 yh1 = rms_apply4(*(device const float4 *)(x + (at) + 132),         \
        scale, rms_gain4(gain, (at) + 132, p.hasGain));                             \
    const float4 yh2 = rms_apply4(*(device const float4 *)(x + (at) + 160),         \
        scale, rms_gain4(gain, (at) + 160, p.hasGain));                             \
    const float4 yh3 = rms_apply4(*(device const float4 *)(x + (at) + 164),         \
        scale, rms_gain4(gain, (at) + 164, p.hasGain));

kernel void gemv_q5_K_blk_norm(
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
        rms_total(rms_sum(x, p.columns, tid), lane, simdgroup, partial),
        p.columns, p.epsilon);
    GEMV_Q5K_BLOCK_BODY
}

kernel void gemv_q5_K_blk_norm_swiglu(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const float *gain [[buffer(7)]],
    device const uchar *upBytes [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[RMS_SIMDGROUPS];
    const float scale = rms_scale(
        rms_total(rms_sum(x, p.columns, tid), lane, simdgroup, partial),
        p.columns, p.epsilon);
    GEMV_SWIGLU_ROWS2
    GEMV_Q5K_BLOCK_ACCUMULATE
    GEMV_SWIGLU_STORE2
}

#undef LOAD_ACTIVATION

/// `q6_K` in the same super-block shape as `gemv_q4_K_blk`, and for the same
/// reason: the per-unit contract makes a lane re-read its block's scale and
/// `d` for every four bytes, and no amount of tuning inside that contract
/// reaches the roof.
///
/// Its scales are plain `int8` — six-bit packing is `q4_K`'s problem, not this
/// one's — so what wins here is the activation held in registers, four
/// independent accumulation chains, and two super-blocks in flight per
/// simdgroup rather than one sequential stream.
///
/// The six-bit weight is assembled with float multiplies rather than shifts:
/// `(qh & 0x03) << 4` on a `uchar4` invites promotion questions, and
/// `* 16.0f` on the float it becomes anyway is the same value with none of
/// them. Sixteen lanes cover a super-block, so a lane reads twelve packed
/// bytes — four of `ql`, four more thirty-two on, four of `qh` — for sixteen
/// weights.
///
/// Measured against the per-unit kernel, GB/s of packed bytes, cold: 1536x8960
/// 25.7 -> 49.0 (1.91x), 8960x1536 25.4 -> 47.7, 1536x1536 33.3 -> 60.2,
/// 49152x1536 35.5 -> **62.2, which is the read roof**, 24576x4864 36.2 ->
/// 59.9, and 256x1536 19.5 -> 29.0. It wins at every shape including the
/// narrow one, so it needs no row-count threshold; two rows a simdgroup is
/// slower everywhere here, unlike the per-unit form it replaces.
///
/// Not bit-identical to that kernel — the accumulation order differs — but
/// 1.9e-07 against the largest row, which is fp32 rounding.
#define GEMV_Q6K_BLOCK_BODY GEMV_BLOCK_ROWS2 GEMV_Q6K_BLOCK_ACCUMULATE GEMV_BLOCK_STORE2

#define GEMV_Q6K_BLOCK_ACCUMULATE                                                   \
    const ushort stream = lane / 16, tid = lane % 16;                               \
    const ushort ip = tid / 8, il = tid % 8, l0 = 4 * il;                           \
    const ushort is = 8 * ip + l0 / 16;                                             \
    const uint blocks = p.unitsPerRow / 64;                                         \
    float sumf[2] = {0.0f, 0.0f};                                                   \
    for (uint ib = stream; ib < blocks; ib += 2) {                                  \
        const uint at = ib * 256 + 128 * ip + l0;                                   \
        LOAD_ACTIVATION(at)                                                         \
        for (short r = 0; r < 2; ++r) {                                             \
            device const uchar *b = rows[r] + (ulong)ib * 210;                      \
            const float d = loadHalf(b + 208);                                      \
            device const uchar *sc = b + 192 + is;                                  \
            const uchar4 q1 = load4(b + 64 * ip + l0);                              \
            const uchar4 q2 = load4(b + 64 * ip + l0 + 32);                         \
            const uchar4 qh = load4(b + 128 + 32 * ip + l0);                        \
            const float4 v0 = float4(short4(q1 & 0x0F) + short4((qh & 0x03) << 4) - 32);\
            float acc = dot(y0, v0) * (float)signedByte(sc[0]);                     \
            const float4 v1 = float4(short4(q2 & 0x0F) + short4((qh & 0x0C) << 2) - 32);\
            acc = fma(dot(y1, v1), (float)signedByte(sc[2]), acc);                  \
            const float4 v2 = float4(short4(q1 >> 4) + short4(qh & 0x30) - 32);     \
            acc = fma(dot(y2, v2), (float)signedByte(sc[4]), acc);                  \
            const float4 v3 = float4(short4(q2 >> 4) + short4((qh & 0xC0) >> 2) - 32);\
            acc = fma(dot(y3, v3), (float)signedByte(sc[6]), acc);                  \
            sumf[r] = fma(d, acc, sumf[r]);                                         \
        }                                                                           \
    }

#define LOAD_ACTIVATION(at)                                                         \
    const float4 y0 = *(device const float4 *)(x + (at) + 0);                       \
    const float4 y1 = *(device const float4 *)(x + (at) + 32);                      \
    const float4 y2 = *(device const float4 *)(x + (at) + 64);                      \
    const float4 y3 = *(device const float4 *)(x + (at) + 96);

#define GEMV_Q6K_BLOCK_SWIGLU_ACCUMULATE GEMV_Q6K_BLOCK_ACCUMULATE

kernel void gemv_q6_K_blk(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const float *residual [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    GEMV_Q6K_BLOCK_BODY
}

kernel void gemv_q6_K_blk_swiglu(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const uchar *upBytes [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    GEMV_SWIGLU_ROWS2
    GEMV_Q6K_BLOCK_SWIGLU_ACCUMULATE
    GEMV_SWIGLU_STORE2
}

#undef LOAD_ACTIVATION

/// The normalising twin, and unlike `q4_K`'s this one is dispatched: `q6_K`
/// takes the fold, so a `q6_K` projection reading a normalised activation
/// runs this rather than a separate `rms_norm` launch.
#define LOAD_ACTIVATION(at)                                                         \
    const float4 y0 = rms_apply4(*(device const float4 *)(x + (at) + 0),            \
        scale, rms_gain4(gain, (at) + 0, p.hasGain));                               \
    const float4 y1 = rms_apply4(*(device const float4 *)(x + (at) + 32),           \
        scale, rms_gain4(gain, (at) + 32, p.hasGain));                              \
    const float4 y2 = rms_apply4(*(device const float4 *)(x + (at) + 64),           \
        scale, rms_gain4(gain, (at) + 64, p.hasGain));                              \
    const float4 y3 = rms_apply4(*(device const float4 *)(x + (at) + 96),           \
        scale, rms_gain4(gain, (at) + 96, p.hasGain));

kernel void gemv_q6_K_blk_norm(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const float *residual [[buffer(6)]],
    device const float *gain [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid2 [[thread_index_in_threadgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[RMS_SIMDGROUPS];
    const float scale = rms_scale(
        rms_total(rms_sum(x, p.columns, tid2), lane, simdgroup, partial),
        p.columns, p.epsilon);
    GEMV_Q6K_BLOCK_BODY
}

kernel void gemv_q6_K_blk_norm_swiglu(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const float *gain [[buffer(7)]],
    device const uchar *upBytes [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid2 [[thread_index_in_threadgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[RMS_SIMDGROUPS];
    const float scale = rms_scale(
        rms_total(rms_sum(x, p.columns, tid2), lane, simdgroup, partial),
        p.columns, p.epsilon);
    GEMV_SWIGLU_ROWS2
    GEMV_Q6K_BLOCK_SWIGLU_ACCUMULATE
    GEMV_SWIGLU_STORE2
}

#undef LOAD_ACTIVATION

DEQUANTISE_MLX_KERNEL(dequantise_mlx4, decodeMLX4)
DEQUANTISE_MLX_KERNEL(dequantise_mlx8, decodeMLX8)
DEQUANTISE_MLX_HALF_KERNEL(dequantise_half_mlx4, decodeMLX4)
DEQUANTISE_MLX_HALF_KERNEL(dequantise_half_mlx8, decodeMLX8)
