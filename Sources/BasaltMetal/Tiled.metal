// Tiled matrix multiplies: the compute-bound half of what a projection can be.
//
// Split from `Dense.metal`, which keeps the GEMVs, because the two are different
// machines rather than two sizes of one. A GEMV is bandwidth-bound at an
// arithmetic intensity near 0.5 and reduces with `simd_sum`; these are
// compute-bound, tile through threadgroup memory and reduce on the matrix units.
// The geometry below is the probe's `gemm_f16_simd`, which measured 1244 GFLOP/s
// against 900 for the fp32 arrangement and 4.8x the register-tiled kernel in the
// same file.
//
// Two things did not survive contact with this package and are marked at the
// site:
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

/// `m`, `n` and `k`. Declared here rather than in `Dense.metal` because only
/// these three kernels read it.
struct GEMMParams {
    uint rows;    // m
    uint columns; // n
    uint inner;   // k
};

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
///
/// `type` is the *destination's* element type rather than the source's, so a
/// kernel may stage an fp32 operand into an fp16 tile. That conversion is the
/// one place the mixed kernel below differs from the two beside it, and it is
/// deliberate: `simdgroup_multiply_accumulate` takes both fragments at the same
/// type, so an fp16 weight matrix and an fp32 activation meet somewhere, and the
/// tile is where they meet.
#define STAGE_TILE(dst, src, outer0, outerLimit, k0, inner, type)                 \
    for (uint t = tid; t < BM * BK; t += TG_THREADS) {                            \
        const uint r = t / BK, c = t % BK;                                        \
        const uint gr = (outer0) + r, gc = (k0) + c;                              \
        dst[c][r] = (gr < (outerLimit) && gc < (inner))                           \
            ? (type)src[(ulong)gr * (inner) + gc] : (type)0;                      \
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

/// `C = A · Wᵀ` with fp16 weights and **fp32 activations**, accumulating fp32.
///
/// **The kernel a compiled prefill region runs, and the reason it is a third
/// variant rather than one of the two above.** Inside a region every activation
/// is fp32 — that is the contract every fused kernel in `Fused.metal` reads and
/// writes, and it is what makes a value pass between them with no conversion. So
/// a batched projection cannot take `gemm_f16`, which wants an fp16 `A` and
/// would need a conversion pass over the whole batch before each of 211 matmuls;
/// and it should not take `gemm_f32`, which measured 900 GFLOP/s against 1244
/// and would need every quantised weight widened to fp32 — 537 MB for this model
/// against 268.
///
/// The activation is narrowed where it is staged, so the narrowing costs nothing
/// beyond the store that was happening anyway. It is a real loss of precision
/// and it is the same one llama.cpp's `mul_mm` takes for the same reason, which
/// matters here because this engine is checked against llama.cpp's greedy output
/// rather than against an exact result.
kernel void gemm_f16w_f32a(
    device const float *A [[buffer(0)]],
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
