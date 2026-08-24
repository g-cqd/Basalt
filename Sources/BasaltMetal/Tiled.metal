// Tiled matrix multiplies: the compute-bound half of what a projection can be.
//
// Split from `Dense.metal`, which keeps the GEMVs, because the two are different
// machines rather than two sizes of one. A GEMV is bandwidth-bound at an
// arithmetic intensity near 0.5 and reduces with `simd_sum`; these are
// compute-bound, tile through threadgroup memory and reduce on the matrix units.
//
// **One body and three instantiations, not three kernels.** They differ only in
// which element type each operand arrives in; everything tuned below — the tile,
// the staging, the fragment layout — is the same measurement in all three, and
// three copies of it is three places for the next tuning pass to disagree with
// itself.
//
// **What the tuning is, and what it was worth.** Stripped of its staging, this
// kernel's fragment loads and matrix multiplies run at 2519 GFLOP/s on this GPU;
// with the staging as first written the whole thing ran at 979. Nearly two
// thirds of the time went on *copying a tile*, not on arithmetic, and the two
// changes that recovered most of it are both about instruction count rather than
// bandwidth — narrowing the activation to fp16 before it is read, which is the
// obvious bandwidth fix, was measured at 4%:
//
//   1. The staging loop's bounds, addresses and destinations are strength
//      reduced, because every one of them is either invariant or advances by a
//      constant: with 128 threads and a 16-deep tile a thread's column never
//      changes and its row advances by eight. 979 to 1079 GFLOP/s.
//   2. It copies four elements at a time. 1079 to 1408. The narrow path is kept
//      for the shapes that cannot: an inner extent that is not a multiple of
//      four, or a weight tensor wrapped in place at a byte offset that is not
//      aligned for a vector load.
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
// owning 32x32 built from 4x4 accumulator fragments.
#define BM 64
#define BN 64
#define BK 16
#define SG 4
#define TG_THREADS 128

/// Where the 8x8 fragment covering outer row `r` and inner element `c` starts.
///
/// **A staged tile is stored one fragment at a time rather than as a matrix**,
/// so `simdgroup_load` reads a single contiguous 64-element run and takes no
/// stride at all. It is the layout llama.cpp's `mul_mm` stages into, and it is
/// what makes the vectorised copy below land four *consecutive* destinations for
/// four consecutive source elements.
#define FRAGMENT(r, c) (((r) / 8 * (BK / 8) + (c) / 8) * 64)

/// Cooperative staging of one tile of an `outer x inner` row-major operand,
/// zero-filled past the edge.
///
/// `type` is the *destination's* element type rather than the source's, so a
/// kernel may stage an fp32 operand into an fp16 tile. That conversion is
/// deliberate: `simdgroup_multiply_accumulate` takes both fragments at the same
/// type, so an fp16 weight matrix and an fp32 activation meet somewhere, and the
/// tile is where they meet.
///
/// Everything a thread needs is computed once and advanced by a constant. With
/// `TG_THREADS` a multiple of `BK` a thread's column is fixed for the whole
/// loop, so the bounds test on it is hoisted out of the loop entirely.
#define STAGE_TILE(dst, src, outer0, outerLimit, k0, inner, type)                  \
    {                                                                             \
        const uint lanes = TG_THREADS / BK;                                       \
        const uint c = tid % BK;                                                  \
        const bool column = (k0) + c < (inner);                                   \
        uint row = (outer0) + tid / BK;                                           \
        ulong from = (ulong)row * (inner) + (k0) + c;                             \
        uint into = FRAGMENT(tid / BK, c) + (tid / BK % 8) * 8 + (c % 8);         \
        for (uint step = 0; step < BM * BK / TG_THREADS; ++step) {                \
            dst[into] = (column && row < (outerLimit)) ? (type)src[from] : (type)0;\
            row += lanes;                                                         \
            from += (ulong)lanes * (inner);                                       \
            into += (lanes / 8) * (BK / 8) * 64;                                  \
        }                                                                         \
    }

/// The same staging four elements at a time, for an operand that admits it.
///
/// A vector load needs the run to be aligned, and both halves of that are
/// checked by the caller: the inner extent must be a multiple of four so a row
/// starts on a boundary, and a weight tensor wrapped in place must begin at one.
/// The bounds test survives unchanged — `k0` is a multiple of the tile depth and
/// `c` of four, so a run that starts inside the matrix ends inside it.
#define STAGE_TILE4(dst, src, outer0, outerLimit, k0, inner, type, source)        \
    {                                                                             \
        const uint lanes = TG_THREADS / (BK / 4);                                 \
        const uint c = (tid % (BK / 4)) * 4;                                      \
        const bool column = (k0) + c < (inner);                                   \
        uint row = (outer0) + tid / (BK / 4);                                     \
        ulong from = (ulong)row * (inner) + (k0) + c;                             \
        uint into =                                                               \
            FRAGMENT(tid / (BK / 4), c) + (tid / (BK / 4) % 8) * 8 + (c % 8);     \
        for (uint step = 0; step < BM * BK / 4 / TG_THREADS; ++step) {            \
            const source##4 got = (column && row < (outerLimit))                  \
                ? *(device const source##4 *)((src) + from) : source##4(0);       \
            *(threadgroup type##4 *)((dst) + into) = (type##4)got;                \
            row += lanes;                                                         \
            from += (ulong)lanes * (inner);                                       \
            into += (lanes / 8) * (BK / 8) * 64;                                  \
        }                                                                         \
    }

/// `C = A · Wᵀ`, accumulating each 8x8 fragment in fp32.
///
/// **Mixed precision is the point of the third instantiation, and the reason the
/// accumulator is narrowed in none of them.** The multiplies run on the matrix
/// units at the tile's rate while the sum stays fp32, so a 4096-long reduction
/// does not lose its low bits. Inside a compiled prefill region every activation
/// is fp32 — that is the contract every fused kernel in `Fused.metal` reads and
/// writes — while a resident weight matrix is fp16, half the bytes of the fp32
/// alternative for precision the matrix units immediately discard. So the
/// activation is narrowed where it is staged, and the narrowing costs nothing
/// beyond the store that was happening anyway. It is a real loss of precision
/// and it is the same one llama.cpp's `mul_mm` takes for the same reason, which
/// matters here because this engine is checked against llama.cpp's greedy output
/// rather than against an exact result.
///
/// - Parameters:
///   - source: the type `A` arrives in.
///   - weight: the type `W` arrives in.
///   - tile: what both are staged as, and therefore what the matrix units
///     multiply.
///   - alignment: bytes a vector load of `weight` needs, which decides whether a
///     weight wrapped in place at an arbitrary offset may take the wide path.
#define TILED_GEMM(name, source, weight, tile, alignment)                         \
    kernel void name(                                                             \
        device const source *A [[buffer(0)]],                                     \
        device const uchar *weightBytes [[buffer(1)]],                            \
        device float *C [[buffer(2)]],                                            \
        constant GEMMParams &p [[buffer(3)]],                                     \
        constant uint &weightOffset [[buffer(4)]],                                \
        uint2 tg [[threadgroup_position_in_grid]],                                \
        uint simdgroup [[simdgroup_index_in_threadgroup]],                        \
        uint tid [[thread_index_in_threadgroup]],                                 \
        uint lane [[thread_index_in_simdgroup]]) {                                \
        threadgroup tile As[BM * BK];                                             \
        threadgroup tile Bs[BN * BK];                                             \
        threadgroup float stage[SG][64];                                          \
        device const weight *W =                                                  \
            (device const weight *)(weightBytes + weightOffset);                  \
                                                                                   \
        simdgroup_float8x8 acc[SG][SG];                                           \
        for (int i = 0; i < SG; ++i) {                                            \
            for (int j = 0; j < SG; ++j) {                                        \
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);      \
            }                                                                     \
        }                                                                         \
        const uint row0 = tg.y * BM, col0 = tg.x * BN;                            \
        const uint sgr = simdgroup / 2, sgc = simdgroup % 2;                      \
        const bool wide = p.inner % 4 == 0;                                       \
        const bool wideWeights = wide && weightOffset % (alignment) == 0;         \
                                                                                   \
        for (uint k0 = 0; k0 < p.inner; k0 += BK) {                               \
            if (wide) {                                                           \
                STAGE_TILE4(As, A, row0, p.rows, k0, p.inner, tile, source)       \
            } else {                                                              \
                STAGE_TILE(As, A, row0, p.rows, k0, p.inner, tile)                \
            }                                                                     \
            /* Changed from the probe: W is `n` rows of `k`, so this stages */    \
            /* exactly as A does rather than reading B row-major by k. */         \
            if (wideWeights) {                                                    \
                STAGE_TILE4(Bs, W, col0, p.columns, k0, p.inner, tile, weight)    \
            } else {                                                              \
                STAGE_TILE(Bs, W, col0, p.columns, k0, p.inner, tile)             \
            }                                                                     \
            threadgroup_barrier(mem_flags::mem_threadgroup);                      \
            _Pragma("clang loop unroll(full)")                                    \
            for (uint k = 0; k < BK; k += 8) {                                    \
                simdgroup_matrix<tile, 8, 8> af[SG], bf[SG];                      \
                _Pragma("clang loop unroll(full)")                                \
                for (int i = 0; i < SG; ++i) {                                    \
                    simdgroup_load(                                               \
                        af[i], As + FRAGMENT(sgr * 32 + i * 8, k), 8,             \
                        ulong2(0, 0), false);                                     \
                }                                                                 \
                _Pragma("clang loop unroll(full)")                                \
                for (int j = 0; j < SG; ++j) {                                    \
                    simdgroup_load(                                               \
                        bf[j], Bs + FRAGMENT(sgc * 32 + j * 8, k), 8,             \
                        ulong2(0, 0), true);                                      \
                }                                                                 \
                _Pragma("clang loop unroll(full)")                                \
                for (int i = 0; i < SG; ++i) {                                    \
                    _Pragma("clang loop unroll(full)")                            \
                    for (int j = 0; j < SG; ++j) {                                \
                        simdgroup_multiply_accumulate(                            \
                            acc[i][j], af[i], bf[j], acc[i][j]);                  \
                    }                                                             \
                }                                                                 \
            }                                                                     \
            threadgroup_barrier(mem_flags::mem_threadgroup);                      \
        }                                                                         \
                                                                                   \
        const bool whole = (row0 + BM <= p.rows) && (col0 + BN <= p.columns);     \
        for (int i = 0; i < SG; ++i) {                                            \
            for (int j = 0; j < SG; ++j) {                                        \
                const uint r = row0 + sgr * 32 + i * 8;                           \
                const uint c = col0 + sgc * 32 + j * 8;                           \
                if (whole) {                                                      \
                    simdgroup_store(                                              \
                        acc[i][j], C + (ulong)r * p.columns + c, p.columns,       \
                        ulong2(0, 0), false);                                     \
                    continue;                                                     \
                }                                                                 \
                /* `simdgroup_store` writes all 64 elements, so an edge tile */   \
                /* goes through threadgroup memory and is copied out under   */   \
                /* bounds checks. */                                              \
                simdgroup_store(                                                  \
                    acc[i][j], &stage[simdgroup][0], 8, ulong2(0, 0), false);     \
                simdgroup_barrier(mem_flags::mem_threadgroup);                    \
                for (uint t = lane; t < 64; t += 32) {                            \
                    const uint rr = r + t / 8, cc = c + t % 8;                    \
                    if (rr < p.rows && cc < p.columns) {                          \
                        C[(ulong)rr * p.columns + cc] = stage[simdgroup][t];      \
                    }                                                             \
                }                                                                 \
                simdgroup_barrier(mem_flags::mem_threadgroup);                    \
            }                                                                     \
        }                                                                         \
    }

/// fp16 throughout. The per-operation path's kernel for an fp16 checkpoint.
TILED_GEMM(gemm_f16, half, half, half, 8)

/// fp32 throughout, for an fp32 checkpoint and for every packing the
/// per-operation path unpacks to fp32 before multiplying.
TILED_GEMM(gemm_f32, float, float, float, 16)

/// fp16 weights against **fp32 activations**, which is what a compiled prefill
/// region runs: its activations are fp32 by contract and its resident weights
/// are fp16 by residency. See the note on mixed precision above.
TILED_GEMM(gemm_f16w_f32a, float, half, half, 8)
