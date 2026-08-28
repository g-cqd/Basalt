// In-register decode only: unpacking to scratch first measured 15ms vs 11ms fp32 for a 3072x3072 Q4_K decode GEMV -- unpacking costs more than the bytes it saves.
// Units are 4 packed bytes, not a whole block: a whole-block unit measured 10 GB/s against a 55 GB/s roof (adjacent lanes 144 bytes apart, 32 cache lines a warp); 4 bytes keeps one warp-wide access contiguous.
#include <metal_stdlib>
using namespace metal;

#include "QuantisedDecoders.h"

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

DEQUANTISE_MLX_KERNEL(dequantise_mlx4, decodeMLX4)
DEQUANTISE_MLX_KERNEL(dequantise_mlx8, decodeMLX8)
DEQUANTISE_MLX_HALF_KERNEL(dequantise_half_mlx4, decodeMLX4)
DEQUANTISE_MLX_HALF_KERNEL(dequantise_half_mlx8, decodeMLX8)
