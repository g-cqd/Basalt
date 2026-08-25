// The gated epilogue: what a tiled GEMM does with its accumulator before it
// stores.
//
// Split out of `Tiled.metal` for the reason `TiledStaging.h` was, and it is the
// same reason: *whether* a kernel has an epilogue is a property of the kernel
// rather than of the loop that reaches it, so the two forms live beside each
// other and the body selects between them by a macro argument.
#ifndef BASALT_TILED_EPILOGUE_H
#define BASALT_TILED_EPILOGUE_H

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "Activation.h"
#include "TiledStaging.h"

// ------------------------------------------------------- The gated epilogue
//
// **What it is for.** A gated feed-forward ends `y = silu(Wg · x) · (Wu · x)`,
// and lowering that literally writes `Wu · x` out to device memory and reads it
// straight back to multiply it. At a 512-position chunk of this model that is
// three megabytes stored and three read per block, plus a launch, for one
// multiply per element. Folding the multiply into the up projection's epilogue
// removes both passes and the launch, and changes no bit: the accumulator is
// already fp32 and the value that used to be stored was this same accumulator,
// so `silu(g) · acc` multiplies exactly the two numbers the elementwise kernel
// multiplied. See ``MetalGraphFusion/Fold/Kind/gatedProjection``.
//
// **The activation is compiled in rather than selected, and that is what makes
// the fold exact rather than close.** Choosing between `silu` and `gelu` on a
// uniform read from the constant table costs a last-place difference on about
// one element in seven — the shader compiler's contraction of `f(g) · acc`
// differs between a branch it can fold and one it cannot, and against the
// elementwise kernel's constant-folded `case 6` that is a real disagreement.
// Measured, not assumed: with the selection in place `MetalGatedGEMMTests`
// reported 2324 of 16384 elements differing by 1.5e-08; with `silu_of` written
// in, none. So this epilogue is silu, ``MetalGraphFusion`` declines the fold for
// a gelu-gated feed-forward by name, and the pairwise gate fold still removes
// that multiply's launch as it always did.
//
// **How the gate reaches the accumulator, and the two ways it must not.**
//
// The obvious way is to load the gate into a fragment of the same type and
// multiply the two slot by slot through `thread_elements()`, which needs no
// knowledge of how a matrix is spread over a simdgroup's lanes. It is correct —
// it was built, and it agreed with the elementwise kernel to the bit — and it is
// **unusable in this toolchain**, for a reason that is worth writing down
// because nothing about it is visible in a correctness test:
//
//   1. `thread_elements()` here returns `thread storage_type &`, not the
//      `thread vec<T, 2> *` the specification describes. Bound with `auto` that
//      deduces a *value*, so every write lands in a copy and the epilogue
//      becomes an exact no-op — a kernel that returns its input unmodified,
//      which reads as success against anything but a gated reference.
//   2. `storage_type` is spelled `vec<T, Cols * Rows>` — the matrix's
//      sixty-four elements rather than a lane's two — so a loop bounded by
//      `sizeof` runs 64 activations a fragment instead of 2.
//   3. And taking a `thread` reference *into* `acc[i][j]` is what actually
//      costs: the accumulator array becomes address-taken and leaves the
//      registers it has to live in. On this kernel that is not a margin. The
//      prefill's 210 projections, on the same 512-row chunk of the same model,
//      all on AC power: **60.8 ms and 1789 GFLOP/s ungated, 168.7 ms and
//      644 GFLOP/s with a `thread_elements()` epilogue** — for an epilogue that
//      touches 32 numbers a lane against a k-loop of eighteen iterations.
//
// So the gate is applied where the accumulator is *already* leaving the
// registers: the copy-out through threadgroup memory that the edge path uses.
// `simdgroup_store` writes all sixty-four elements of a fragment whatever the
// caller wants, so a tile that straddles an operand already goes that way; a
// gated kernel simply always does, and reads its gate at the same index it
// writes. Nothing is address-taken, `acc` stays where it is, and what the
// epilogue costs is one store and one load of threadgroup memory per fragment.
#define GATE_PARAM0
#define GATE_PARAM1 device const float *G [[buffer(5)]],
#define GATE_PARAM(g) BASALT_CAT(GATE_PARAM, g)

/// Whether a kernel may take the fast store at all.
///
/// `false` for the gated twins, which is what routes every one of their
/// fragments through the copy-out below rather than through `simdgroup_store`
/// straight to `C`. The bounds test that path carries is a compare and a select
/// on a *store* — not the predicated device *load* the staging's test would be —
/// so a gated kernel over exact tiles pays for it and nothing else.
#define GATE_WHOLEABLE0 true
#define GATE_WHOLEABLE1 false
#define GATE_WHOLEABLE(g) BASALT_CAT(GATE_WHOLEABLE, g)

/// The gate for one output element, or the element untouched.
#define GATE_EDGE0(v, rr, cc, cols) (v)
#define GATE_EDGE1(v, rr, cc, cols)                                               \
    (silu_of(G[(ulong)(rr) * (cols) + (cc)]) * (v))
#define GATE_EDGE(g, ...) BASALT_CAT(GATE_EDGE, g)(__VA_ARGS__)

#endif
