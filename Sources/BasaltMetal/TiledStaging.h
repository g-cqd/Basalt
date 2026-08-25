// How a tile of an operand gets from device memory into threadgroup memory.
//
// Split out of `Tiled.metal` because the staging is now four macros rather than
// two, and because *which* pair a kernel uses is a property of the kernel and
// not of the loop that calls it. See the note on instantiation in `Tiled.metal`.
//
// **The staging is read into registers first and deposited afterwards**, rather
// than each element being loaded and stored in one step. The two loops issue the
// same instructions in the same order to the same addresses; the difference is
// that every device load of a k-block is now in flight before the first
// threadgroup store of that block waits on one. Measured on the shapes a prefill
// of the 30-block model runs: 132.6 ms to 127.5 for the whole prefill's GEMMs,
// which is 1273 GFLOP/s to 1324.
//
// **Every operand extent is checked, and the check is on the outer index only.**
// A `k` past the operand's edge must arrive as zero, because it contributes to
// output elements the epilogue keeps. An outer index past the edge could in
// principle be anything -- it only reaches outputs that are discarded -- but it
// is zero-filled here anyway, so that a staged tile never depends on memory the
// kernel was not given.
#ifndef BASALT_TILED_STAGING_H
#define BASALT_TILED_STAGING_H

/// Where the 8x8 fragment covering outer row `r` and inner element `c` starts,
/// in a tile of depth `bk`.
///
/// **A staged tile is stored one fragment at a time rather than as a matrix**,
/// so `simdgroup_load` reads a single contiguous 64-element run and takes no
/// stride at all. It is the layout llama.cpp's `mul_mm` stages into, and it is
/// what makes the vectorised copy below land four *consecutive* destinations for
/// four consecutive source elements.
#define FRAGMENT(r, c, bk) (((r) / 8 * ((bk) / 8) + (c) / 8) * 64)

#define BASALT_CAT_(a, b) a##b
#define BASALT_CAT(a, b) BASALT_CAT_(a, b)

/// Steps a thread takes to cover its share of an `outer x bk` tile, at `per`
/// elements a step.
#define STEPS4(outer, bk, threads) ((outer) * (bk) / 4 / (threads))
#define STEPS1(outer, bk, threads) ((outer) * (bk) / (threads))
#define STEPS4X(outer, bk, threads) STEPS4(outer, bk, threads)
#define STEPS(per, outer, bk, threads) BASALT_CAT(STEPS, per)(outer, bk, threads)

/// What a thread holds one step in, at `per` elements a step.
#define REG4(tile) tile##4
#define REG1(tile) tile
#define REG4X(tile) tile##4
#define REG(per, tile) BASALT_CAT(REG, per)(tile)

/// Whether this threadgroup's tile lies wholly inside the output.
///
/// A *test* for the two staging widths that may straddle an edge, and the
/// constant `true` for the one the host only dispatches over exact tiles --
/// which is what deletes the epilogue's bounds-checked copy rather than merely
/// not taking it.
#define WHOLE4(bm, bn) ((row0 + (bm) <= p.rows) && (col0 + (bn) <= p.columns))
#define WHOLE1(bm, bn) WHOLE4(bm, bn)
#define WHOLE4X(bm, bn) true
#define WHOLE(per, bm, bn) BASALT_CAT(WHOLE, per)(bm, bn)

/// Reads one k-block of a row-major `outer x inner` operand into registers.
///
/// Four elements a step. A vector load needs the run to be aligned, and both
/// halves of that are the caller's to establish: the inner extent must be a
/// multiple of four so a row starts on a boundary, and a weight tensor wrapped
/// in place must begin at one. Which kernel a projection is dispatched to is
/// what carries that guarantee -- see `Tiled.metal`.
///
/// Everything a thread needs is computed once and advanced by a constant. With
/// `threads` a multiple of `bk / 4` a thread's column is fixed for the whole
/// loop, so the bounds test on it is hoisted out of the loop entirely.
#define PREFETCH4(reg, src, outer0, outerLimit, k0, inner, tile, source, outer, bk, threads) \
    {                                                                             \
        const uint lanes = (threads) / ((bk) / 4);                                \
        const uint c = (tid % ((bk) / 4)) * 4;                                    \
        const bool column = (k0) + c < (inner);                                   \
        uint row = (outer0) + tid / ((bk) / 4);                                   \
        ulong from = (ulong)row * (inner) + (k0) + c;                             \
        _Pragma("clang loop unroll(full)")                                        \
        for (uint s = 0; s < STEPS4(outer, bk, threads); ++s) {                   \
            reg[s] = (column && row < (outerLimit))                               \
                ? (tile##4)(*(device const source##4 *)((src) + from))            \
                : tile##4(0);                                                     \
            row += lanes;                                                         \
            from += (ulong)lanes * (inner);                                       \
        }                                                                         \
    }

/// The same, one element a step, for a shape a vector load cannot reach: an
/// inner extent that is not a multiple of four, or a weight tensor wrapped in
/// place at a byte offset that is not aligned for a vector load.
#define PREFETCH1(reg, src, outer0, outerLimit, k0, inner, tile, source, outer, bk, threads) \
    {                                                                             \
        const uint lanes = (threads) / (bk);                                      \
        const uint c = tid % (bk);                                                \
        const bool column = (k0) + c < (inner);                                   \
        uint row = (outer0) + tid / (bk);                                         \
        ulong from = (ulong)row * (inner) + (k0) + c;                             \
        _Pragma("clang loop unroll(full)")                                        \
        for (uint s = 0; s < STEPS1(outer, bk, threads); ++s) {                   \
            reg[s] = (column && row < (outerLimit)) ? (tile)src[from] : (tile)0;  \
            row += lanes;                                                         \
            from += (ulong)lanes * (inner);                                       \
        }                                                                         \
    }

/// Writes a prefetched k-block into the threadgroup tile, fragment by fragment.
///
/// **The destination advances by a constant, and that is only sound while a
/// thread's step is a whole number of fragment rows.** A step moves a thread
/// `threads / (bk / 4)` rows down the tile; the fragment a row lands in advances
/// by `(lanes / 8) * (bk / 8)` and the offset *within* the fragment does not
/// move at all -- but only because `lanes` is a multiple of eight. At four the
/// increment evaluates to zero and every step writes over the last, which is the
/// bug the assert below exists to make un-shippable rather than silent. It is
/// not hypothetical: the one-at-a-time twin had exactly it.
#define DEPOSIT4(dst, reg, tile, outer, bk, threads)                              \
    {                                                                             \
        static_assert((threads) / ((bk) / 4) % 8 == 0,                            \
            "a staging step must move a whole number of fragment rows");          \
        const uint lanes = (threads) / ((bk) / 4);                                \
        const uint c = (tid % ((bk) / 4)) * 4;                                    \
        uint into = FRAGMENT(tid / ((bk) / 4), c, bk)                             \
            + (tid / ((bk) / 4) % 8) * 8 + (c % 8);                               \
        _Pragma("clang loop unroll(full)")                                        \
        for (uint s = 0; s < STEPS4(outer, bk, threads); ++s) {                   \
            *(threadgroup tile##4 *)((dst) + into) = reg[s];                      \
            into += (lanes / 8) * ((bk) / 8) * 64;                                \
        }                                                                         \
    }

/// The same four elements a step, for an operand this threadgroup cannot run
/// off the end of.
///
/// **Every test in ``PREFETCH4`` is gone, and none of them was free.** The
/// conditional there guards a *device load*, so it cannot be lowered to a load
/// and a select — that would read memory the kernel was not given — and what it
/// compiles to instead is a predicated or branched load for each of the eight
/// runs a thread stages per k-block. Which is work no dispatch over exact tiles
/// needs: the caller has already established that this threadgroup's rows and
/// columns are all inside the operand and that the reduction is a whole number
/// of k-blocks deep, so every address this loop forms is one it may read.
///
/// The guarantee is the host's, and it is stated in one place:
/// ``TiledGEMM/kernel(inner:weightOffset:rows:columns:)``.
#define PREFETCH4X(reg, src, outer0, outerLimit, k0, inner, tile, source, outer, bk, threads) \
    {                                                                             \
        const uint lanes = (threads) / ((bk) / 4);                                \
        const uint c = (tid % ((bk) / 4)) * 4;                                    \
        ulong from = (ulong)((outer0) + tid / ((bk) / 4)) * (inner) + (k0) + c;   \
        _Pragma("clang loop unroll(full)")                                        \
        for (uint s = 0; s < STEPS4(outer, bk, threads); ++s) {                   \
            reg[s] = (tile##4)(*(device const source##4 *)((src) + from));        \
            from += (ulong)lanes * (inner);                                       \
        }                                                                         \
    }

/// The deposit does not change: a tile that was staged without a bounds test
/// still lands in threadgroup memory the same way, and the zero-filling the test
/// used to do was never the deposit's business.
#define DEPOSIT4X(...) DEPOSIT4(__VA_ARGS__)

/// The same, one element a step.
///
/// **The destination is recomputed from the row rather than advanced**, because
/// this twin is the one whose step is *not* a whole number of fragment rows: at
/// `bk = 32` and 128 threads a step moves four rows, so both the fragment index
/// and the offset inside it change, and there is no constant to add. This is the
/// slow path by construction and an address computation a step costs nothing
/// against the scalar load it accompanies.
#define DEPOSIT1(dst, reg, tile, outer, bk, threads)                              \
    {                                                                             \
        const uint lanes = (threads) / (bk);                                      \
        const uint c = tid % (bk);                                                \
        uint row = tid / (bk);                                                    \
        _Pragma("clang loop unroll(full)")                                        \
        for (uint s = 0; s < STEPS1(outer, bk, threads); ++s) {                   \
            dst[FRAGMENT(row, c, bk) + (row % 8) * 8 + (c % 8)] = reg[s];         \
            row += lanes;                                                         \
        }                                                                         \
    }

#define PREFETCH(per, ...) BASALT_CAT(PREFETCH, per)(__VA_ARGS__)
#define DEPOSIT(per, ...) BASALT_CAT(DEPOSIT, per)(__VA_ARGS__)

#endif
