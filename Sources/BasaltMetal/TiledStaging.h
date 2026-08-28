// Staged in two phases (read to registers, then deposit) rather than load-and-store in one step: every device load of a k-block is in flight before the first threadgroup store waits on one. Measured: 132.6ms to 127.5ms for the whole prefill's GEMMs (1273 to 1324 GFLOP/s).
// Both the outer and k index are checked, though only k strictly needs to be: a k past the edge must be zero (it reaches kept outputs), while an outer index past the edge only reaches discarded outputs -- zero-filled anyway so a staged tile never depends on memory the kernel wasn't given.
#ifndef BASALT_TILED_STAGING_H
#define BASALT_TILED_STAGING_H

/// Fragment-major layout (not row-major), so `simdgroup_load` reads one contiguous 64-element run with no stride -- the layout llama.cpp's `mul_mm` uses, and what lets the vectorised copy below land four consecutive destinations for four consecutive sources.
#define FRAGMENT(r, c, bk) (((r) / 8 * ((bk) / 8) + (c) / 8) * 64)

#define BASALT_CAT_(a, b) a##b
#define BASALT_CAT(a, b) BASALT_CAT_(a, b)

#define STEPS4(outer, bk, threads) ((outer) * (bk) / 4 / (threads))
#define STEPS1(outer, bk, threads) ((outer) * (bk) / (threads))
#define STEPS4X(outer, bk, threads) STEPS4(outer, bk, threads)
#define STEPS(per, outer, bk, threads) BASALT_CAT(STEPS, per)(outer, bk, threads)

#define REG4(tile) tile##4
#define REG1(tile) tile
#define REG4X(tile) tile##4
#define REG(per, tile) BASALT_CAT(REG, per)(tile)

/// `WHOLE4X` is compile-time `true` (not a runtime check that happens to always pass), for the exact-tile dispatch -- this deletes the epilogue's bounds-checked copy rather than merely skipping it.
#define WHOLE4(bm, bn) ((row0 + (bm) <= p.rows) && (col0 + (bn) <= p.columns))
#define WHOLE1(bm, bn) WHOLE4(bm, bn)
#define WHOLE4X(bm, bn) true
#define WHOLE(per, bm, bn) BASALT_CAT(WHOLE, per)(bm, bn)

/// Vector load requires the caller to guarantee alignment: the inner extent must be a multiple of four (a row starts on a boundary) and any wrapped weight tensor must begin aligned -- carried by which kernel a projection is dispatched to.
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

/// One element a step, for a shape a vector load can't reach: an inner extent not a multiple of four, or a wrapped weight tensor misaligned for a vector load.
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

/// Destination advances by a constant only because `lanes` is a multiple of eight; at four the increment is zero and every step silently overwrites the last (a real bug the one-at-a-time twin had) -- the `static_assert` below exists to make that un-shippable.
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

/// No bounds test at all (unlike `PREFETCH4`): a conditional device load can't lower to a select (that would read memory not given), so it compiles to a predicated/branched load per run instead -- work no dispatch over exact tiles needs, since the host guarantees every address here is in bounds.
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

/// Just an alias for `DEPOSIT4`: zero-filling was `PREFETCH`'s job, not the deposit's, so an unchecked stage still deposits the same way.
#define DEPOSIT4X(...) DEPOSIT4(__VA_ARGS__)

/// Destination is recomputed every step, not advanced by a constant: at `bk = 32`/128 threads a step moves four rows, so both the fragment index and offset-within-fragment change -- the slow path by construction, but the recomputation costs nothing against the scalar load beside it.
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
