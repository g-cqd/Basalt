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
#include "Activation.h"
#include "TiledEpilogue.h"
#include "TiledStaging.h"
using namespace metal;

/// `m`, `n` and `k`.
///
/// Declared here rather than in `Dense.metal` because only these kernels read
/// it.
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
///   - per: how a thread stages — `4` elements at a time, `1`, or `4X` for four
///     at a time with no bounds test at all. A *kernel* property rather than a
///     branch, which is what the last of the three changes below is about, and
///     `4X` is the same argument carried one step further: see the note on the
///     exact kernel at the bottom.
///   - gate: `1` for the twin whose epilogue scales the accumulator by an
///     activation of buffer 5, `0` for the one that has no buffer 5 at all. A
///     kernel property and not a flag, because a kernel that declares an
///     argument no dispatch binds fails Metal's validation layer — which is the
///     only automatic check that this module's kernels and its dispatches still
///     agree.
#define TILED_GEMM(name, source, weight, tile, bm, bn, bk, sgr, sgc, per, gate)   \
    kernel void name(                                                             \
        device const source *A [[buffer(0)]],                                     \
        device const uchar *weightBytes [[buffer(1)]],                            \
        device float *C [[buffer(2)]],                                            \
        constant GEMMParams &p [[buffer(3)]],                                     \
        constant uint &weightOffset [[buffer(4)]],                                \
        GATE_PARAM(gate)                                                          \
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
        /* edge path below borrow it. Constant-true in the exact kernel, which */ \
        /* deletes that path rather than merely not taking it. */                 \
        const bool whole = WHOLE(per, bm, bn);                                    \
        for (uint i = 0; i < rowFragments; ++i) {                                 \
            for (uint j = 0; j < columnFragments; ++j) {                          \
                const uint r = row0 + mine * ((bm) / (sgr)) + i * 8;              \
                const uint c = col0 + minc * ((bn) / (sgc)) + j * 8;              \
                if (whole) {                                                      \
                    GATE_WHOLE(gate, acc[i][j], r, c, p.columns)                  \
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
                        C[(ulong)rr * p.columns + cc] = GATE_EDGE(                \
                            gate, stage[simdgroup * 64 + t], rr, cc, p.columns);  \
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
// **The largest thing left in the staging was not an instruction count but a
// *test*, and taking it out was worth 11%.** The prefill's first chunk, timed
// alone on the device clock over the projections' dispatches only:
//
//     the checked staging                           67.99 ms   1599 GFLOP/s
//     the unchecked twin, on shapes with no edge     60.23 ms   1805 GFLOP/s
//
// The reason it is worth so much more than the arithmetic it removes is that the
// test guards a *device load*. A compare and a select would be four instructions
// a k-block; a conditional load cannot be lowered that way, because a load that
// runs and is then discarded is a load of memory the kernel was not given. What
// it lowers to is eight predicated or branched loads a thread a k-block, on a
// loop that runs eighteen or forty-eight times per projection. See
// `gemm_f16w_f32a_exact` below, and `PREFETCH4X` in `TiledStaging.h`.
//
// **Three things were built, measured and thrown away, and they are the three
// the obvious reading of the gap suggests.** None is a matter of opinion:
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
//   - *A 128x64 tile over eight simdgroups.* This is the geometry the sweep
//     above never actually tried: every row of it laid four simdgroups over the
//     tile, so its 128x64 gave each of them 64x32 and the +12% it reported was
//     register pressure. Doubling the simdgroups with the tile holds a lane at
//     the same 32x32, the same 16 accumulators and the same
//     `maxTotalThreadsPerThreadgroup` of 768, and cuts a thread's staging from
//     eight vector loads a k-block to six for identical arithmetic — on a 512-row
//     chunk whose every extent is a whole number of tiles, so no padding is
//     traded for it. It is **slower**: 67.99 ms to 69.48, and 71.11 when taken
//     only on the projections wide enough to fill the machine. A quarter of the
//     staging does not buy back what a barrier over eight simdgroups instead of
//     four costs, which is the same finding the 128x128 row of the sweep reports
//     for a different reason. The tile is closed in both directions now.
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
TILED_GEMM(gemm_f16, half, half, half, 64, 64, 16, 2, 2, 4, 0)
TILED_GEMM(gemm_f16_narrow, half, half, half, 64, 64, 16, 2, 2, 1, 0)

/// fp32 throughout, for an fp32 checkpoint and for every packing the
/// per-operation path unpacks to fp32 before multiplying. Unmeasured, and so
/// unchanged, for the reason above.
TILED_GEMM(gemm_f32, float, float, float, 64, 64, 16, 2, 2, 4, 0)
TILED_GEMM(gemm_f32_narrow, float, float, float, 64, 64, 16, 2, 2, 1, 0)

/// The gated twins of the fp32 family.
///
/// **Here because a fold this backend plans must be a fold every packing can
/// honour.** A projection whose weights are fp32 takes the family above, which
/// has no unchecked twin and no narrow-activation twin — and if it had no gated
/// twin either, ``MetalGraphFusion`` would plan a fold that
/// ``TiledGEMM/kernel(inner:weightOffset:rows:columns:gating:)`` quietly
/// answered with an *ungated* kernel. That does not fail: it drops the gate
/// entirely and produces fluent text. Two instantiations are cheaper than a rule
/// the planner has to remember.
TILED_GEMM(gemm_f32_gated, float, float, float, 64, 64, 16, 2, 2, 4, 1)
TILED_GEMM(gemm_f32_narrow_gated, float, float, float, 64, 64, 16, 2, 2, 1, 1)

/// fp16 weights against **fp32 activations**, which is what a compiled prefill
/// region runs: its activations are fp32 by contract and its resident weights
/// are fp16 by residency. See the note on mixed precision above.
///
/// 32 deep, which is the one thing the geometry sweep moved.
TILED_GEMM(gemm_f16w_f32a, float, half, half, 64, 64, 32, 2, 2, 4, 0)
TILED_GEMM(gemm_f16w_f32a_narrow, float, half, half, 64, 64, 32, 2, 2, 1, 0)

/// fp16 weights against **fp16 activations**, for the values a region is allowed
/// to keep narrow.
///
/// **The same kernel, with the widening deleted rather than moved.** Every
/// instantiation above stages its activation as `half` whatever it arrives in,
/// because that is what the matrix units multiply — so a projection whose
/// operand is already `half` was converting a value it was about to round
/// anyway. ``MetalNarrowing`` decides which operands those are, and the rule it
/// applies is that *every* reader of the value is one of these: a normalisation
/// read only by projections is exactly as narrow in memory as it already was in
/// the multiply, so the region computes the same bits with half the activation
/// traffic and four fewer conversions a thread a k-block.
///
/// Three twins for the three reasons the fp32 family has three: a vector load
/// needs an inner extent that is a multiple of four, and a shape with no edge
/// anywhere may delete the staging's bounds tests.
TILED_GEMM(gemm_f16w_f16a, half, half, half, 64, 64, 32, 2, 2, 4, 0)
TILED_GEMM(gemm_f16w_f16a_narrow, half, half, half, 64, 64, 32, 2, 2, 1, 0)

/// The same kernel over a shape that has no edge anywhere: rows and columns both
/// whole multiples of 64, and a reduction a whole number of 32-deep blocks long.
///
/// **A third kernel for the same reason there is a second one.** The bounds test
/// in the staging is not a compare and a select — it guards a device load, so it
/// cannot be hoisted into one — and it is not the epilogue's `whole` test either,
/// which is taken once. It is eight predicated loads per thread per k-block, on
/// a loop that runs eighteen or forty-eight times a projection. Compiling that
/// away for the shapes that do not need it is the same trade the `_narrow` twin
/// already makes, one step further along.
///
/// **The shapes that reach it are every prefill projection of an aligned model.**
/// A model's output widths and reductions are 64-aligned far more often than not
/// — this one's are 576, 192 and 1536 wide over reductions of 576 and 1536 — and
/// the one extent that is genuinely arbitrary, the number of positions in the
/// chunk, is made a multiple of 64 by the allocator rather than by the kernel:
/// see ``MetalGraphBuilder/activationBytes(of:)``. A threadgroup covers 64
/// positions whether or not the chunk has them, so the padded rows are arithmetic
/// that was happening anyway and the padding buys the room to store it. The host
/// decides in ``TiledGEMM/kernel(inner:weightOffset:rows:columns:)``, which is
/// also where the guarantee this kernel runs on is written down.
///
/// The two chunks of the benchmark's 795-token prompt, timed alone on the device
/// clock over the projections' dispatches only:
///
///     chunk    checked            unchecked
///     512      67.99 ms  1599     60.80 ms  1788 GFLOP/s
///     283      44.96 ms  1337     40.86 ms  1663 GFLOP/s   (padded to 320 rows)
///
/// and 172-175 ms of whole prefill to 161-164 across every checkpoint the
/// comparison runs, alternated against the binary built before this pass.
TILED_GEMM(gemm_f16w_f32a_exact, float, half, half, 64, 64, 32, 2, 2, 4X, 0)

/// The same promise for the narrow-activation family.
TILED_GEMM(gemm_f16w_f16a_exact, half, half, half, 64, 64, 32, 2, 2, 4X, 0)

// ------------------------------------------------------------- gated twins
//
// The same six, each scaling its accumulator by an activation of buffer 5 before
// it stores. Six rather than one because the staging width, the edge and the
// activation's element type are all kernel properties here, and being gated is a
// fourth: an argument a kernel declares and a dispatch does not bind fails
// Metal's validation layer, and validation is the only automatic check that this
// module's kernels and its call sites still agree.
//
// A projection that is not gated does not reach these and pays nothing for them.
TILED_GEMM(gemm_f16w_f32a_gated, float, half, half, 64, 64, 32, 2, 2, 4, 1)
TILED_GEMM(gemm_f16w_f32a_narrow_gated, float, half, half, 64, 64, 32, 2, 2, 1, 1)
TILED_GEMM(gemm_f16w_f32a_exact_gated, float, half, half, 64, 64, 32, 2, 2, 4X, 1)
TILED_GEMM(gemm_f16w_f16a_gated, half, half, half, 64, 64, 32, 2, 2, 4, 1)
TILED_GEMM(gemm_f16w_f16a_narrow_gated, half, half, half, 64, 64, 32, 2, 2, 1, 1)
TILED_GEMM(gemm_f16w_f16a_exact_gated, half, half, half, 64, 64, 32, 2, 2, 4X, 1)
