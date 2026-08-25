// Tiled matrix multiplies: the compute-bound half of what a projection can be.
//
// Split from `Dense.metal`, which keeps the GEMVs, because the two are different
// machines rather than two sizes of one. A GEMV is bandwidth-bound at an
// arithmetic intensity near 0.5 and reduces with `simd_sum`; these are
// compute-bound, tile through threadgroup memory and reduce on the matrix units.
//
// **One body and six instantiations, not six kernels.** They differ in which
// element type each operand arrives in, how deep a pass down the reduction goes,
// and whether the staging may use a vector load; everything else tuned below is
// the same measurement in all of them, and six copies of it is six places for
// the next tuning pass to disagree with itself.
//
// **What the staging costs, and what it is not.** Stripped of its staging this
// kernel runs its fragment loads and multiplies at 1549 GFLOP/s against 1137 for
// the whole thing as it shipped, so a third of the time went on getting a tile
// into threadgroup memory. That third is *instructions*, not bytes: the same
// kernel with every staged load rewritten to land inside a 32 KiB window -- the
// same address arithmetic, the same stores, but nothing missing cache -- runs at
// 1276, recovering only a sixth of the gap. What made it faster was removing
// work from the staging loop, and the three things that did are recorded at the
// bottom of this file with what each was worth.
//
// **The tile is a macro argument, because a tile question cannot be settled by
// reasoning.** A tile of `BM x BN` stages `(BM + BN) * BK` elements to do
// `2 * BM * BN * BK` flops, so the staging is amortised over a *ratio* -- 64
// flops per staged element at 64x64, 128 at 128x128 -- which says a bigger tile
// should win. Against that: a taller tile wastes more of an edge and a wider one
// wastes more of a narrow matrix, and both are real on this model, whose key and
// value projections are 192 columns wide and whose second prompt chunk is 283
// rows tall. Five geometries were built and measured; the note at the bottom
// records what they cost and why the amortisation argument is wrong here.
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
#include "TiledStaging.h"
using namespace metal;

/// `m`, `n` and `k`. Declared here rather than in `Dense.metal` because only
/// these three kernels read it.
struct GEMMParams {
    uint rows;    // m
    uint columns; // n
    uint inner;   // k
};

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
///   - bm, bn, bk: the threadgroup tile — output rows, output columns, and how
///     deep a pass down the reduction goes.
///   - sgr, sgc: how the simdgroups are laid over the tile. Their product times
///     32 is the thread count, and each simdgroup owns `bm/sgr` by `bn/sgc`
///     outputs in 8x8 fragments — so `bm/sgr/8 * bn/sgc/8 * 2` registers a lane,
///     which is what bounds how large a tile may usefully get.
///   - per: elements a thread stages at a time, 4 or 1. A *kernel* property
///     rather than a branch, which is what the last of the three changes below
///     is about.
#define TILED_GEMM(name, source, weight, tile, bm, bn, bk, sgr, sgc, per)         \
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
        constexpr uint threads = (sgr) * (sgc) * 32;                              \
        constexpr uint rowFragments = (bm) / (sgr) / 8;                           \
        constexpr uint columnFragments = (bn) / (sgc) / 8;                        \
        /* Aligned because the epilogue reads this same storage as `float`. */    \
        alignas(16) threadgroup tile As[(bm) * (bk)];                             \
        threadgroup tile Bs[(bn) * (bk)];                                         \
        threadgroup float *stage = (threadgroup float *)As;                       \
        device const weight *W =                                                  \
            (device const weight *)(weightBytes + weightOffset);                  \
                                                                                   \
        simdgroup_float8x8 acc[rowFragments][columnFragments];                    \
        for (uint i = 0; i < rowFragments; ++i) {                                 \
            for (uint j = 0; j < columnFragments; ++j) {                          \
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);      \
            }                                                                     \
        }                                                                         \
        const uint row0 = tg.y * (bm), col0 = tg.x * (bn);                        \
        const uint mine = simdgroup / (sgc), minc = simdgroup % (sgc);            \
        REG(per, tile) aReg[STEPS(per, bm, bk, threads)];                         \
        REG(per, tile) bReg[STEPS(per, bn, bk, threads)];                         \
                                                                                   \
        for (uint k0 = 0; k0 < p.inner; k0 += (bk)) {                             \
            /* W is `n` rows of `k`, so it stages exactly as A does rather */     \
            /* than being read row-major by k. */                                 \
            PREFETCH(per, aReg, A, row0, p.rows, k0, p.inner, tile, source, bm, bk, threads) \
            PREFETCH(per, bReg, W, col0, p.columns, k0, p.inner, tile, weight, bn, bk, threads) \
            DEPOSIT(per, As, aReg, tile, bm, bk, threads)                         \
            DEPOSIT(per, Bs, bReg, tile, bn, bk, threads)                         \
            threadgroup_barrier(mem_flags::mem_threadgroup);                      \
            _Pragma("clang loop unroll(full)")                                    \
            for (uint k = 0; k < (bk); k += 8) {                                  \
                simdgroup_matrix<tile, 8, 8> af[rowFragments], bf[columnFragments]; \
                _Pragma("clang loop unroll(full)")                                \
                for (uint i = 0; i < rowFragments; ++i) {                         \
                    simdgroup_load(                                               \
                        af[i],                                                    \
                        As + FRAGMENT(mine * ((bm) / (sgr)) + i * 8, k, bk), 8,   \
                        ulong2(0, 0), false);                                     \
                }                                                                 \
                _Pragma("clang loop unroll(full)")                                \
                for (uint j = 0; j < columnFragments; ++j) {                      \
                    simdgroup_load(                                               \
                        bf[j],                                                    \
                        Bs + FRAGMENT(minc * ((bn) / (sgc)) + j * 8, k, bk), 8,   \
                        ulong2(0, 0), true);                                      \
                }                                                                 \
                _Pragma("clang loop unroll(full)")                                \
                for (uint i = 0; i < rowFragments; ++i) {                         \
                    _Pragma("clang loop unroll(full)")                            \
                    for (uint j = 0; j < columnFragments; ++j) {                  \
                        simdgroup_multiply_accumulate(                            \
                            acc[i][j], af[i], bf[j], acc[i][j]);                  \
                    }                                                             \
                }                                                                 \
            }                                                                     \
            threadgroup_barrier(mem_flags::mem_threadgroup);                      \
        }                                                                         \
                                                                                   \
        /* Past this barrier nothing reads `As` again, which is what lets the */  \
        /* edge path below borrow it. */                                          \
        const bool whole = (row0 + (bm) <= p.rows) && (col0 + (bn) <= p.columns); \
        for (uint i = 0; i < rowFragments; ++i) {                                 \
            for (uint j = 0; j < columnFragments; ++j) {                          \
                const uint r = row0 + mine * ((bm) / (sgr)) + i * 8;              \
                const uint c = col0 + minc * ((bn) / (sgc)) + j * 8;              \
                if (whole) {                                                      \
                    simdgroup_store(                                              \
                        acc[i][j], C + (ulong)r * p.columns + c, p.columns,       \
                        ulong2(0, 0), false);                                     \
                    continue;                                                     \
                }                                                                 \
                /* `simdgroup_store` writes all 64 elements, so an edge tile */   \
                /* goes through threadgroup memory and is copied out under   */   \
                /* bounds checks. Each simdgroup owns its own 64 floats of   */   \
                /* the borrowed tile, so there is nothing to order between   */   \
                /* them and `simdgroup_barrier` is enough.                   */   \
                simdgroup_store(                                                  \
                    acc[i][j], stage + simdgroup * 64, 8, ulong2(0, 0), false);   \
                simdgroup_barrier(mem_flags::mem_threadgroup);                    \
                for (uint t = lane; t < 64; t += 32) {                            \
                    const uint rr = r + t / 8, cc = c + t % 8;                    \
                    if (rr < p.rows && cc < p.columns) {                          \
                        C[(ulong)rr * p.columns + cc] = stage[simdgroup * 64 + t]; \
                    }                                                             \
                }                                                                 \
                simdgroup_barrier(mem_flags::mem_threadgroup);                    \
            }                                                                     \
        }                                                                         \
    }

// ---------------------------------------------------------- The instantiations
//
// **The geometry sweep, and what it settled.** Five geometries were built and
// measured end to end on a 795-token prefill of the 30-block model, on the
// device clock so a busy machine could not move the answer:
//
//     64x64  k=16   203.7 ms      the geometry this file shipped with
//     64x128 k=16   226.4 ms      +11%
//     128x64 k=16   227.4 ms      +12%
//     128x128 k=16 2297.1 ms      11x, and the reason is register pressure:
//                                 eight simdgroups owning 32x64 each is 64
//                                 accumulator registers a lane before the
//                                 operands, and the kernel spills
//     64x64  k=32   196.2 ms      -3.7%, and what ships
//     64x64  k=64   225.0 ms      +10%
//
// So the staging-amortisation argument for a wider tile — that `(BM+BN)*BK`
// elements staged for `2*BM*BN*BK` flops improves with area — **is wrong on this
// GPU**. Doubling the tile here doubles the threads too, so the staging per
// *thread* per flop falls by only a quarter, while a `threadgroup_barrier` now
// gathers eight simdgroups instead of four and the threadgroup memory doubles so
// fewer threadgroups stay resident on a core.
//
// **What the staging inside that tile then gave up, on the same prefill's GEMMs
// alone, timed on the device clock at 1136.8 GFLOP/s to start with:**
//
//     one staging width per kernel, not a branch    148.5 -> 138.3 ms
//     the edge scratch borrows the A tile           138.3 -> 132.6 ms
//     read a k-block to registers, then deposit     132.6 -> 127.5 ms
//
// and 1136.8 GFLOP/s to 1323.7. All three are the same effect twice over --
// fewer instructions in the staging loop, and more room for the ones left.
//
//   1. The `wide`/`narrow` choice used to be a runtime branch inside the k-loop,
//      so both bodies were compiled into every kernel and the register allocator
//      budgeted for the larger. Making it a kernel property took
//      `maxTotalThreadsPerThreadgroup` from 640 to 704 and cost 10 ms. Which
//      kernel a projection gets is now the host's decision, taken where the two
//      facts it needs — the inner extent, and the weight's byte offset — are
//      already known.
//   2. The edge path's 64 floats a simdgroup used to be their own threadgroup
//      array, which put this kernel at 9216 bytes and so three threadgroups to a
//      32 KiB core. Borrowing the A tile, which nothing reads after the last
//      barrier, puts it at 8192 and four.
//   3. See `TiledStaging.h`.
//
// **Two things were built, measured and thrown away, and they are the two the
// obvious reading of the gap suggests.** Neither is a matter of opinion:
//
//   - *Software pipelining* — prefetching the next k-block into registers under
//     this one's multiplies — costs more in registers than it recovers in
//     latency: 127.5 ms to 129.6, with `maxTotalThreadsPerThreadgroup` falling
//     768 to 640. The 16 extra registers a thread must hold across the whole
//     multiply block are worth more than the load latency they hide.
//   - *Clamping the outer bound instead of testing it* — reading the last row
//     rather than zero, which is safe because a tile row past the edge only
//     reaches outputs the epilogue discards — is not cheaper: 138.3 ms to 139.0.
//     A `min` costs what a compare and select cost.
//
// **And one that does not exist to try.** `simdgroup_async_copy` and its
// `simdgroup_event` are absent from this Metal toolchain (32023, SDK MacOSX27),
// as is `matmul2d`; there is no `metal_simdgroup_event` header to include. The
// staging is hand-written because nothing else is on offer.

// ------------------------------------------------------------------ 64 x 64
// 128 threads as four simdgroups in a 2x2 arrangement, each owning 32x32 built
// from 4x4 accumulator fragments.
//
// Each type pair ships twice: the `_narrow` twin stages one element at a time
// and is what runs when a vector load cannot be aligned. ``MetalKernel`` names
// them in pairs and the two call sites choose between them by the same rule.

/// fp16 throughout. The per-operation path's kernel for an fp16 checkpoint.
///
/// Left at a 16-deep reduction: the sweep above was run on the mixed-precision
/// kernel a compiled region actually uses, and this one was not measured. The
/// same change is very likely to pay here too, which is not a reason to make it.
TILED_GEMM(gemm_f16, half, half, half, 64, 64, 16, 2, 2, 4)
TILED_GEMM(gemm_f16_narrow, half, half, half, 64, 64, 16, 2, 2, 1)

/// fp32 throughout, for an fp32 checkpoint and for every packing the
/// per-operation path unpacks to fp32 before multiplying. Unmeasured, and so
/// unchanged, for the reason above.
TILED_GEMM(gemm_f32, float, float, float, 64, 64, 16, 2, 2, 4)
TILED_GEMM(gemm_f32_narrow, float, float, float, 64, 64, 16, 2, 2, 1)

/// fp16 weights against **fp32 activations**, which is what a compiled prefill
/// region runs: its activations are fp32 by contract and its resident weights
/// are fp16 by residency. See the note on mixed precision above.
///
/// 32 deep, which is the one thing the geometry sweep moved.
TILED_GEMM(gemm_f16w_f32a, float, half, half, 64, 64, 32, 2, 2, 4)
TILED_GEMM(gemm_f16w_f32a_narrow, float, half, half, 64, 64, 32, 2, 2, 1)
