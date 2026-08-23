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
using namespace metal;

/// `k`, `n`, and the byte offset of the weight tensor inside its wrapping
/// buffer.
///
/// The offset exists because `newBufferWithBytesNoCopy` demands a page-aligned
/// pointer and a mapped tensor starts wherever the file put it. The host rounds
/// down to the page and passes the remainder here rather than copying a
/// gigabyte to buy alignment.
struct GEMVParams {
    uint columns;      // k — the reduction length
    uint rowCount;     // n — output features
    uint rowStride;    // bytes between weight rows
    uint weightOffset; // bytes from the buffer's start to weight element 0
};

struct GEMMParams {
    uint rows;    // m
    uint columns; // n
    uint inner;   // k
};

// ------------------------------------------------------------------ GEMV
// One simdgroup per output row, eight rows per threadgroup. The probe used 256
// threads per row with a threadgroup-memory reduction tree; this arrangement
// does the same total work with `simd_sum` alone — no threadgroup memory, no
// barrier, and eight independent row streams in flight per threadgroup instead
// of one. Both are measured in the benchmark target.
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
    if (lane == 0) { y[row] = total; }
}

/// `y = W · x` for fp32 weights and fp32 activations.
kernel void gemv_f32(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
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
    if (lane == 0) { y[row] = total; }
}

/// The probe's own arrangement — 256 threads per row, reduced through
/// threadgroup memory — kept so the two can be compared on this machine rather
/// than argued about.
kernel void gemv_f16_wide(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GEMVParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint width [[threads_per_threadgroup]]) {
    if (row >= p.rowCount) { return; }
    device const half *w = (device const half *)(weightBytes + p.weightOffset
                                                 + (ulong)row * p.rowStride);
    float total = 0;
    const uint vectors = p.columns / 4;
    for (uint v = lane; v < vectors; v += width) {
        const half4 wv = *(device const half4 *)(w + v * 4);
        const float4 xv = *(device const float4 *)(x + v * 4);
        total += (float)wv.x * xv.x + (float)wv.y * xv.y
               + (float)wv.z * xv.z + (float)wv.w * xv.w;
    }
    for (uint c = vectors * 4 + lane; c < p.columns; c += width) {
        total = fma((float)w[c], x[c], total);
    }
    total = simd_sum(total);
    threadgroup float partial[32];
    if (lane % 32 == 0) { partial[lane / 32] = total; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float sum = 0;
        for (uint i = 0; i < width / 32; ++i) { sum += partial[i]; }
        y[row] = sum;
    }
}

// ------------------------------------------------------------------ GEMM
// 64x64 threadgroup tile, 128 threads = 4 simdgroups in a 2x2 arrangement, each
// owning 32x32 built from 4x4 accumulator fragments. Identical geometry to the
// probe's `gemm_f16_simd`, so the 1244 GFLOP/s it measured is the number this
// kernel is held to.
#define BM 64
#define BN 64
#define BK 16
#define SG 4
#define TG_THREADS 128

/// Cooperative k-major staging of one tile of an `outer x inner` row-major
/// operand, zero-filled past the edge.
#define STAGE_TILE(dst, src, outer0, outerLimit, k0, inner, type)                 \
    for (uint t = tid; t < BM * BK; t += TG_THREADS) {                            \
        const uint r = t / BK, c = t % BK;                                        \
        const uint gr = (outer0) + r, gc = (k0) + c;                              \
        dst[c][r] = (gr < (outerLimit) && gc < (inner))                           \
            ? src[(ulong)gr * (inner) + gc] : (type)0;                            \
    }

/// `C = A · Wᵀ` in fp16, accumulating each 8x8 fragment in fp32.
///
/// Mixed precision is the point: the multiplies run on the matrix units at fp16
/// rate while the sum stays fp32, so a 4096-long reduction does not lose its low
/// bits. The probe accumulated in fp16 because it only ever checked a relative
/// error against random data at one shape.
kernel void gemm_f16(
    device const half *A [[buffer(0)]],
    device const uchar *weightBytes [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant GEMMParams &p [[buffer(3)]],
    constant uint &weightOffset [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half As[BK][BM];
    threadgroup half Bs[BK][BN];
    threadgroup float stage[SG][64];
    device const half *W = (device const half *)(weightBytes + weightOffset);

    simdgroup_float8x8 acc[SG][SG];
    for (int i = 0; i < SG; ++i) {
        for (int j = 0; j < SG; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    const uint row0 = tg.y * BM, col0 = tg.x * BN;
    const uint sgr = simdgroup / 2, sgc = simdgroup % 2;

    for (uint k0 = 0; k0 < p.inner; k0 += BK) {
        STAGE_TILE(As, A, row0, p.rows, k0, p.inner, half)
        // Changed from the probe: W is `n` rows of `k`, so this stages exactly
        // as A does rather than reading B row-major by k.
        STAGE_TILE(Bs, W, col0, p.columns, k0, p.inner, half)
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (uint k = 0; k < BK; k += 8) {
            simdgroup_half8x8 af[SG], bf[SG];
#pragma clang loop unroll(full)
            for (int i = 0; i < SG; ++i) {
                simdgroup_load(af[i], &As[k][sgr * 32 + i * 8], BM, ulong2(0, 0), true);
            }
#pragma clang loop unroll(full)
            for (int j = 0; j < SG; ++j) {
                simdgroup_load(bf[j], &Bs[k][sgc * 32 + j * 8], BN, ulong2(0, 0), false);
            }
#pragma clang loop unroll(full)
            for (int i = 0; i < SG; ++i) {
#pragma clang loop unroll(full)
                for (int j = 0; j < SG; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool whole = (row0 + BM <= p.rows) && (col0 + BN <= p.columns);
    for (int i = 0; i < SG; ++i) {
        for (int j = 0; j < SG; ++j) {
            const uint r = row0 + sgr * 32 + i * 8;
            const uint c = col0 + sgc * 32 + j * 8;
            if (whole) {
                simdgroup_store(acc[i][j], C + (ulong)r * p.columns + c, p.columns,
                                ulong2(0, 0), false);
                continue;
            }
            // `simdgroup_store` writes all 64 elements, so an edge tile goes
            // through threadgroup memory and is copied out under bounds checks.
            simdgroup_store(acc[i][j], &stage[simdgroup][0], 8, ulong2(0, 0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint t = lane; t < 64; t += 32) {
                const uint rr = r + t / 8, cc = c + t % 8;
                if (rr < p.rows && cc < p.columns) {
                    C[(ulong)rr * p.columns + cc] = stage[simdgroup][t];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/// `C = A · Wᵀ` in fp32. Same geometry; the probe measured this arrangement at
/// 900 GFLOP/s against 1244 for the fp16 one.
kernel void gemm_f32(
    device const float *A [[buffer(0)]],
    device const uchar *weightBytes [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant GEMMParams &p [[buffer(3)]],
    constant uint &weightOffset [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float As[BK][BM];
    threadgroup float Bs[BK][BN];
    threadgroup float stage[SG][64];
    device const float *W = (device const float *)(weightBytes + weightOffset);

    simdgroup_float8x8 acc[SG][SG];
    for (int i = 0; i < SG; ++i) {
        for (int j = 0; j < SG; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    const uint row0 = tg.y * BM, col0 = tg.x * BN;
    const uint sgr = simdgroup / 2, sgc = simdgroup % 2;

    for (uint k0 = 0; k0 < p.inner; k0 += BK) {
        STAGE_TILE(As, A, row0, p.rows, k0, p.inner, float)
        STAGE_TILE(Bs, W, col0, p.columns, k0, p.inner, float)
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (uint k = 0; k < BK; k += 8) {
            simdgroup_float8x8 af[SG], bf[SG];
#pragma clang loop unroll(full)
            for (int i = 0; i < SG; ++i) {
                simdgroup_load(af[i], &As[k][sgr * 32 + i * 8], BM, ulong2(0, 0), true);
            }
#pragma clang loop unroll(full)
            for (int j = 0; j < SG; ++j) {
                simdgroup_load(bf[j], &Bs[k][sgc * 32 + j * 8], BN, ulong2(0, 0), false);
            }
#pragma clang loop unroll(full)
            for (int i = 0; i < SG; ++i) {
#pragma clang loop unroll(full)
                for (int j = 0; j < SG; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool whole = (row0 + BM <= p.rows) && (col0 + BN <= p.columns);
    for (int i = 0; i < SG; ++i) {
        for (int j = 0; j < SG; ++j) {
            const uint r = row0 + sgr * 32 + i * 8;
            const uint c = col0 + sgc * 32 + j * 8;
            if (whole) {
                simdgroup_store(acc[i][j], C + (ulong)r * p.columns + c, p.columns,
                                ulong2(0, 0), false);
                continue;
            }
            simdgroup_store(acc[i][j], &stage[simdgroup][0], 8, ulong2(0, 0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint t = lane; t < 64; t += 32) {
                const uint rr = r + t / 8, cc = c + t % 8;
                if (rr < p.rows && cc < p.columns) {
                    C[(ulong)rr * p.columns + cc] = stage[simdgroup][t];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
