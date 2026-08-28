// Dequantise-in-register kernels: the packings a real backend must read
// without ever materialising an fp32 weight matrix.
//
// **Why this file exists.** The CPU oracle unpacks a weight row into scratch and
// then multiplies it, and the measured consequence is an inversion: the same
// 3072x3072 decode GEMV takes 15 ms in Q4_K against 11 ms in fp32, because
// unpacking costs more than the 3.6x fewer bytes it saves. Materialising the
// weights is the whole cause. Every kernel here decodes inside the loop that
// consumes the value, so a Q4_K row costs its 4.5 bits per weight of bandwidth
// and nothing else.
//
// **The layouts are `ggml`'s, byte for byte**, transcribed from
// `BasaltCore/Tensor/BlockDequantiser.swift` and its `+KQuant` half, which are
// the reference. Four traps are reproduced deliberately and are the reason a
// naive port produces fluent garbage rather than a crash:
//
//   - Q4_0 splits its nibbles across the block: low nibbles are outputs 0-15 and
//     high nibbles outputs 16-31. They are *not* interleaved.
//   - Q6_K interleaves output in strides of 32 across a 128-weight half-block,
//     with a signed int8 scale per sixteen weights and a -32 bias.
//   - Every fp16 in these blocks is unaligned. `block_q6_K`'s scale sits at byte
//     208 of 210 and `block_q4_K`'s `dmin` at byte 2, and a mapped tensor starts
//     wherever the file put it, so no load here may assume alignment.
//   - MLX packs low-order-first into 32-bit words with scales and biases in
//     *sibling tensors*, which is why an MLX 4-bit tensor and a GGUF one cannot
//     share a kernel even though both are 4-bit.
//
// **On the unit of work.** A decoder handles one *unit*, and the units are sized
// so that lane `l` of a simdgroup touches the bytes immediately after lane
// `l-1`. That is not a detail. The first version of this file gave each lane a
// whole block, which is the obvious decomposition and reads correctly — and ran
// the Q4_K decode GEMV at 10 GB/s against a 55 GB/s roof, because adjacent lanes
// were then 144 bytes apart and every warp-wide access touched thirty-two
// different cache lines. Sizing the unit at four packed bytes instead makes one
// warp-wide access one contiguous run, and lets the activation be read four at a
// time as well.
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

/// Repeated from `Dense.metal` rather than shared through
/// `QuantisedDecoders.h`, because that header is about block layouts and this is
/// about what a projection does with its result. Two `inline` definitions in two
/// translation units are one function after linking; the reason it is worth
/// having at all is written where it is first defined.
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

// ------------------------------------------------------------------ kernels
//
// Ten packings times two consumers is twenty kernels that differ only in which
// decoder they name. They are generated rather than written out, so the dispatch
// skeleton — one simdgroup per output row, eight rows per threadgroup, `simd_sum`
// and no threadgroup memory — exists once and cannot drift between packings.
#define ROWS_PER_THREADGROUP 8

/// `y = W · x` for one ggml packing, decoding in registers.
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

/// `y = W · rms_norm(x)` for one ggml packing — the same skeleton, normalising
/// its operand as it reads it.
///
/// **Twelve of these exist because there are twelve GEMVs**, and the alternative
/// — one launch that normalises and stores the row for its siblings to read —
/// was priced at 361 launches in 301 groups against this form's 361 in 241. The
/// barrier is the whole point of the fold, and a value one launch writes and two
/// others read still has one. See ``MetalFoldPricingTests``.
///
/// **The reduction happens before the row guard, and that is not tidiness.**
/// `rms_total` contains a `threadgroup_barrier`, and `row >= p.rowCount` is true
/// for *some* simdgroups of the last threadgroup whenever the output width is
/// not a multiple of eight. A barrier that only some of a threadgroup's
/// simdgroups reach is undefined behaviour, so every thread reduces and only
/// then does the tail return.
///
/// Every line of the arithmetic comes from `Normalisation.h`, which `rms_norm`
/// also calls; see the note there on why that is the exactness argument.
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

/// The same again, applying the normalisation **once per threadgroup** into
/// threadgroup memory rather than once per simdgroup at the point of use.
///
/// The reduction is untouched — it was already threadgroup-wide, and it was
/// never the redundant part. What moves is the *application*: the same 256
/// threads that reduced then write `rms_apply` of their own share of the row
/// into `staged`, and the eight simdgroups read that instead of re-deriving it.
/// See ``StagedDotSink`` for what it is worth and where it stops being worth it.
///
/// **Two barriers now, and both are required.** `rms_total` ends with one, so
/// every thread has the total before any computes the scale; this adds a second
/// after the staging loop, so every element is written before any simdgroup
/// reads it. Both are reached by the whole threadgroup for the reason the row
/// guard is still below them: `row >= p.rowCount` is true for some simdgroups of
/// the last threadgroup whenever the output width is not a multiple of eight,
/// and a barrier only some of a threadgroup reaches is undefined behaviour.
///
/// The staging loop needs no such care — it is indexed by
/// `thread_index_in_threadgroup` and strides by `RMS_THREADS`, so it covers the
/// row exactly once however many simdgroups go on to return.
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

/// Unpacks one ggml packing into fp32, one thread per unit.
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

/// The same, into fp16, for a compiled prefill region's resident weights.
///
/// A second family rather than a widening pass after the fp32 one, because the
/// intermediate would be the largest allocation in the process — 113 MB for this
/// model's head alone — and would exist only to be read once and halved.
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
GEMV_KERNEL(gemv_q6_K, decodeQ6_K)

GEMV_NORM_KERNEL(gemv_q4_0_norm, decodeQ4_0)
GEMV_NORM_KERNEL(gemv_q4_1_norm, decodeQ4_1)
GEMV_NORM_KERNEL(gemv_q5_0_norm, decodeQ5_0)
GEMV_NORM_KERNEL(gemv_q5_1_norm, decodeQ5_1)
GEMV_NORM_KERNEL(gemv_q8_0_norm, decodeQ8_0)
GEMV_NORM_KERNEL(gemv_q4_K_norm, decodeQ4_K)
GEMV_NORM_KERNEL(gemv_q5_K_norm, decodeQ5_K)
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
DEQUANTISE_KERNEL(dequantise_q6_K, decodeQ6_K)

DEQUANTISE_HALF_KERNEL(dequantise_half_q4_0, decodeQ4_0)
DEQUANTISE_HALF_KERNEL(dequantise_half_q4_1, decodeQ4_1)
DEQUANTISE_HALF_KERNEL(dequantise_half_q5_0, decodeQ5_0)
DEQUANTISE_HALF_KERNEL(dequantise_half_q5_1, decodeQ5_1)
DEQUANTISE_HALF_KERNEL(dequantise_half_q8_0, decodeQ8_0)
DEQUANTISE_HALF_KERNEL(dequantise_half_q4_K, decodeQ4_K)
DEQUANTISE_HALF_KERNEL(dequantise_half_q5_K, decodeQ5_K)
DEQUANTISE_HALF_KERNEL(dequantise_half_q6_K, decodeQ6_K)

/// Output rows one simdgroup of an MLX GEMV produces.
///
/// **Four at four bits, one at eight, and the difference was measured rather
/// than reasoned.** Four rows takes the whole four-bit MLX decode step from
/// 38.0 GB/s to 62.8 — the M1's measured 62.9 GB/s read roof, and 1.65x — and
/// takes the same shapes at eight bits from 64.3 GB/s to 63.6, which is a loss.
/// See `GPURoof mlx`.
///
/// The reason is a ratio, and it is the same ratio that decides why this is not
/// a general fact about rows per simdgroup. A lane's activation loads are
/// amortised over the rows it produces, so four rows is a quarter of the
/// `float4` loads per row; what that is worth depends on how much of the kernel
/// the activation loads *were*. Per four packed bytes `decodeMLX4` issues one
/// weight load, four sibling-plane byte loads and two `float4` activation loads
/// — the activation is two of five, and removing three quarters of it is 1.41x.
/// `decodeMLX8`'s four bytes are four weights, so it reads *one* `float4`, the
/// activation is one of six, and there is a quarter as much to take; and the
/// packing moves twice the bytes per weight, which puts it at the roof already.
/// `decodeQ4_K` issues thirteen loads for its four bytes because it re-derives
/// a super-block's scale pair every time, so the same change is 1.06x there,
/// and `decodeQ8_0` is at the roof like MLX8. Both GGUF families were measured
/// under `GPURoof shared` and both came back a wash, so the GGUF kernels keep
/// one row each.
///
/// **It changes no bit.** Each row is decoded by the same decoder over the same
/// units in the same order and folded by the same `simd_sum` over the same
/// thirty-two lanes; only which simdgroup holds which row moves.
#define MLX4_ROWS_PER_SIMDGROUP 4
#define MLX8_ROWS_PER_SIMDGROUP 1

/// Row bases and sibling-plane bases for the `R` rows a simdgroup starting at
/// `base` owns.
///
/// **The row index is clamped rather than guarded**, because a threadgroup that
/// overhangs the matrix must still read bytes the matrix owns: reading row
/// `rowCount - 1` twice costs nothing and produces a total that the store then
/// discards, where reading past the tensor is a fault. `spare` is the largest
/// offset from `base` that is still a row, and `base < rowCount` is the caller's
/// guard, so it never underflows.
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

/// MLX needs the two sibling planes as well, so its kernels take three buffers.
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

/// The MLX pair again, normalising. Buffer 7 is the gain, after the two sibling
/// planes and the residual, so that every GEMV in this module declares the same
/// index for the same thing.
///
/// **The threadgroup stays 256 threads and the reduction is untouched.** Four
/// simdgroups at 128 threads measured faster still — 1.56x against this form's
/// 1.47x under a barrier every second launch — and it is not available here:
/// `rms_sum` strides by `RMS_THREADS` and `rms_total` folds `RMS_SIMDGROUPS`
/// partials in index order, so a threadgroup of another width computes a
/// different normalisation, and this file's whole claim is that the fold
/// changes no bit. See ``Normalisation.h``.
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

/// The four-bit pair again at one row a simdgroup — **the control for
/// `MLX4_ROWS_PER_SIMDGROUP`, kept because an isolated benchmark is not the
/// engine.**
///
/// Four rows was adopted on a shape sweep whose smallest matrix was 4864 rows,
/// where it is 1.79x. A decode step's own projections are 896 rows and 128, and
/// four rows divides the threadgroup count by four: 896 rows is 28 threadgroups
/// on a part with eight cores, and 128 rows is four. The isolated sweep says the
/// four-row form still wins at 896 (1.24x) and loses at 128 (0.72x); this pair
/// exists so ``MetalKernel/mlxFourBitRowsPerSimdgroup`` can put the same
/// question to a compiled region with its real barriers, which is the only
/// authority this project accepts. It changes no bit either way.
GEMV_MLX_KERNEL(gemv_mlx4_r1, decodeMLX4, 1)
GEMV_MLX_NORM_KERNEL(gemv_mlx4_r1_norm, decodeMLX4, 1)

/// The four-bit GEMV with each lane owning contiguous *runs* of four units —
/// half a group — instead of units strided across the simdgroup. **An
/// experiment, and the race refused it: 0.76-0.78x of the shipping kernel on
/// every shape — wide, square and skinny — minima over eleven alternated
/// windows.** Kept as the priced negative, because the argument for it reads
/// well enough to be rebuilt by someone who has not seen the number.
///
/// What the race showed is that the kernel is memory-*issue* bound, not
/// ALU-bound: the strided layout's adjacent lanes load adjacent four-byte
/// spans, so a simdgroup covers one contiguous 128-byte line per step, where
/// this layout's lanes sit sixteen bytes apart and scatter each step across
/// four lines. The same total bytes move either way; the per-instruction
/// coalescing does not, and it is worth more than the forty percent of vector
/// fmas the fold removes. mlx's `qmv` gets its version of this fold at a
/// *different* thread-to-weight mapping, and porting that mapping — not this
/// one — is what remains if the row's gated windows still demand it.
///
/// Two things the run layout was priced on buying:
///
/// * **One scale and one bias per thirty-two weights instead of per eight.**
///   A run lies inside one group by construction — groups are eight units and
///   runs are four, aligned — so the plane loads fall fourfold. In the strided
///   layout each lane's consecutive units land in different groups, and there
///   is nothing to amortise.
/// * **The affine fold.** `Σ (q·s + b)·x` over a run is `s·Σ q·x + b·Σ x`, and
///   `Σ x` does not depend on the row — computed once per run, it serves all
///   four rows. Per thirty-two weights per row the strided form spends sixteen
///   vector fmas (eight applying the affine, eight folding the dot); this form
///   spends ten, and moves the weight-nibble interleave onto vectors it was
///   already holding.
///
/// The price is occupancy on skinny rows: 896 columns is 112 units, 28 runs,
/// so four lanes of each simdgroup idle. The big projections — 4864 columns,
/// 92.6% of a decode step's bytes — give every lane four to five runs.
///
/// **Not bit-identical to `gemv_mlx4`, by the fold.** The same sum in a
/// different association and distribution, exactly as the registered split is
/// to the kernel it replaced; the race that decides this kernel checks it to
/// fp32 rounding against the shipping form, and the 9/9 identity gate has the
/// final word if it is ever wired in.
kernel void gemv_mlx4_runs(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const uchar *scales [[buffer(4)]],
    device const uchar *biases [[buffer(5)]],
    device const float *residual [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint base = (group * ROWS_PER_THREADGROUP + simdgroup) * 4;
    if (base >= p.rowCount) { return; }
    const MLXRowBases<4> bases = mlx_row_bases<4>(weightBytes, p, base);
    const uint shift = ctz(p.groupSize >> 3);
    device const half *scaleHalves = (device const half *)scales;
    device const half *biasHalves = (device const half *)biases;
    float4 scaledAcc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 biasedAcc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    /* The inner trip count is the literal four, not `min(4, remainder)`: a  */
    /* runtime bound is exactly the defect that poisoned the reverted        */
    /* attention experiments — it stops the unroll and the pipelining with   */
    /* it. Every unit count this engine produces is a multiple of four       */
    /* (columns are multiples of thirty-two), so there is no tail; a caller  */
    /* that wired this in would guard that at emit.                          */
    for (uint run = lane * 4; run + 4 <= p.unitsPerRow; run += 32 * 4) {
        const uint groupIndex = run >> shift;
        float4 sx = 0.0f;
        float4 qx[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (ushort u = 0; u < 4; ++u) {
            const uint unit = run + u;
            const uint at = unit * 8;
            const float4 xa = *(device const float4 *)(x + at);
            const float4 xb = *(device const float4 *)(x + at + 4);
            sx += xa + xb;
            for (short r = 0; r < 4; ++r) {
                const uchar4 packed = load4(bases.row[r] + (ulong)unit * 4);
                const float4 low = float4(packed & 0x0F);
                const float4 high = float4(packed >> 4);
                // Even weights are the low nibbles, odd the high — the same
                // interleave `decodeMLX4` documents.
                const float4 first = float4(low.x, high.x, low.y, high.y);
                const float4 second = float4(low.z, high.z, low.w, high.w);
                qx[r] = fma(first, xa, fma(second, xb, qx[r]));
            }
        }
        for (short r = 0; r < 4; ++r) {
            const uint slot = bases.groupBase[r] + groupIndex;
            scaledAcc[r] = fma(float4(scaleHalves[slot]), qx[r], scaledAcc[r]);
            biasedAcc[r] = fma(float4(biasHalves[slot]), sx, biasedAcc[r]);
        }
    }
    for (short r = 0; r < 4; ++r) {
        const float4 folded = scaledAcc[r] + biasedAcc[r];
        const float total = simd_sum(folded.x + folded.y + folded.z + folded.w);
        const uint row = base + (uint)r;
        if (lane == 0 && row < p.rowCount) {
            y[row] = add_residual(total, residual, row, p.hasResidual);
        }
    }
}
/// The four-bit GEMV with mlx `qmv`'s arithmetic on **our own weight
/// mapping** — the second experiment, built after the first one's race showed
/// which half of `qmv` matters. **The race refused this one too: 0.90x wide
/// and square, 0.99x skinny.** With both of `qmv`'s halves now priced
/// separately — its layout at 0.74-0.79x, its algebra at 0.90-0.99x — the
/// shipping kernel's form is measured optimal on this hardware among every
/// variant anyone has proposed: the kernel is memory-issue bound, the affine
/// fmas it "wastes" ride in slots the loads leave idle, and arithmetic moved
/// or shared is bookkeeping added to the critical resource. Kept beside its
/// sibling as the other half of the negative.
///
/// The run-layout experiment above ported `qmv`'s *algebra* onto a coarser
/// mapping and lost a quarter to scattered loads. Reading `qmv`'s actual
/// source shows its mapping is ours: one 32-bit word of weights per lane per
/// step, adjacent lanes adjacent words, one 128-byte line per simdgroup step.
/// What it does differently is arithmetic order: the activation slice and its
/// sum are held once per unit and shared across the simdgroup's four rows,
/// and each row spends `s·Σ(q·x) + b·Σx` — no affine applied per weight, no
/// interleave swizzle per row. Per eight weights per row that is three vector
/// fmas and a scalar against the shipping form's four vector fmas and two
/// swizzles.
///
/// Raced by ``MetalGEMVRunsTests`` beside the run-layout negative; wired into
/// no region until the race says so.
kernel void gemv_mlx4_qdot(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    device const uchar *scales [[buffer(4)]],
    device const uchar *biases [[buffer(5)]],
    device const float *residual [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint base = (group * ROWS_PER_THREADGROUP + simdgroup) * 4;
    if (base >= p.rowCount) { return; }
    const MLXRowBases<4> bases = mlx_row_bases<4>(weightBytes, p, base);
    const uint shift = ctz(p.groupSize >> 3);
    device const half *scaleHalves = (device const half *)scales;
    device const half *biasHalves = (device const half *)biases;
    float4 scaledAcc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float biasedAcc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint unit = lane; unit < p.unitsPerRow; unit += 32) {
        const uint at = unit * 8;
        const float4 xa = *(device const float4 *)(x + at);
        const float4 xb = *(device const float4 *)(x + at + 4);
        // The activation rearranged once for all four rows: even elements pair
        // with the low nibbles, odd with the high — the swizzle the shipping
        // form pays per row moves here and is paid once.
        const float4 evens = float4(xa.x, xa.z, xb.x, xb.z);
        const float4 odds = float4(xa.y, xa.w, xb.y, xb.w);
        const float sum =
            xa.x + xa.y + xa.z + xa.w + xb.x + xb.y + xb.z + xb.w;
        const uint groupIndex = unit >> shift;
        for (short r = 0; r < 4; ++r) {
            const uchar4 packed = load4(bases.row[r] + (ulong)unit * 4);
            const float4 quantsByEvens = float4(packed & 0x0F) * evens;
            const float4 folded = fma(float4(packed >> 4), odds, quantsByEvens);
            const uint slot = bases.groupBase[r] + groupIndex;
            scaledAcc[r] = fma(float4(scaleHalves[slot]), folded, scaledAcc[r]);
            biasedAcc[r] = fma((float)biasHalves[slot], sum, biasedAcc[r]);
        }
    }
    for (short r = 0; r < 4; ++r) {
        const float4 partial = scaledAcc[r];
        const float total =
            simd_sum(partial.x + partial.y + partial.z + partial.w + biasedAcc[r]);
        const uint row = base + (uint)r;
        if (lane == 0 && row < p.rowCount) {
            y[row] = add_residual(total, residual, row, p.hasResidual);
        }
    }
}

DEQUANTISE_MLX_KERNEL(dequantise_mlx4, decodeMLX4)
DEQUANTISE_MLX_KERNEL(dequantise_mlx8, decodeMLX8)
DEQUANTISE_MLX_HALF_KERNEL(dequantise_half_mlx4, decodeMLX4)
DEQUANTISE_MLX_HALF_KERNEL(dequantise_half_mlx8, decodeMLX8)
