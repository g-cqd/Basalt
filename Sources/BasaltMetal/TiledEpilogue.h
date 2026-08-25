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
// **How the gate reaches the accumulator.** An accumulator fragment is a
// `simdgroup_float8x8` whose elements are spread across the simdgroup's lanes by
// a mapping this language does not specify. It does not need to be specified:
// the gate is loaded into a fragment *of the same type* covering the same eight
// by eight output positions, so slot `i` of lane `l` names the same output
// element in both. Multiplying them slot by slot through `thread_elements()` is
// therefore an elementwise product of the two tiles whatever the mapping is.
//
// **`thread_elements()` returns a reference here, not a pointer, and binding it
// with `auto` silently copies.** The Metal spec describes a `thread vec<T, 2> *`;
// this toolchain (32023, SDK MacOSX27) returns `thread storage_type &`, which
// `auto` deduces as a *value*. The result compiles, runs, and discards every
// write — the epilogue becomes an exact no-op, which is not a wrong answer but
// an unmodified one, and it is invisible to anything that does not compare
// against a gated reference. So the reference is spelled out rather than
// deduced, and `MetalGatedGEMMTests` compares this epilogue against the
// elementwise kernel it replaces rather than against a host re-derivation.
//
// The edge path needs none of that. It already copies out element by element
// under a bounds test, so the gate is read at the same index and multiplied
// there — which is also what keeps a gated dispatch safe on a shape whose tiles
// straddle the operand, where a fragment load of the gate would read memory the
// kernel was not given.
#define GATE_PARAM0
#define GATE_PARAM1 device const float *G [[buffer(5)]],
#define GATE_PARAM(g) BASALT_CAT(GATE_PARAM, g)

#define GATE_WHOLE0(acc, r, c, cols)
#define GATE_WHOLE1(acc, r, c, cols)                                              \
    {                                                                             \
        simdgroup_float8x8 gateTile;                                              \
        simdgroup_load(gateTile, G + (ulong)(r) * (cols) + (c), (cols),           \
                       ulong2(0, 0), false);                                      \
        thread simdgroup_float8x8::storage_type &accSlots =                       \
            (acc).thread_elements();                                              \
        thread simdgroup_float8x8::storage_type &gateSlots =                      \
            gateTile.thread_elements();                                           \
        _Pragma("clang loop unroll(full)")                                        \
        for (uint slot = 0; slot < GATE_SLOTS; ++slot) {                          \
            accSlots[slot] = silu_of(gateSlots[slot]) * accSlots[slot];           \
        }                                                                         \
    }
#define GATE_WHOLE(g, ...) BASALT_CAT(GATE_WHOLE, g)(__VA_ARGS__)

/// Slots of an 8x8 fragment one lane holds.
///
/// Read off the type rather than assumed to be two: `thread_elements()` here
/// hands back the fragment's whole `storage_type`, and how much of it belongs to
/// a lane is the compiler's business. Scaling every slot is correct at any
/// answer, because the gate fragment is laid out identically.
#define GATE_SLOTS (sizeof(simdgroup_float8x8::storage_type) / sizeof(float))

/// The same product for a tile that straddles an operand's edge, where the
/// accumulator is already being copied out one element at a time under a bounds
/// test and the gate is simply read at the same index.
#define GATE_EDGE0(v, rr, cc, cols) (v)
#define GATE_EDGE1(v, rr, cc, cols)                                               \
    (silu_of(G[(ulong)(rr) * (cols) + (cc)]) * (v))
#define GATE_EDGE(g, ...) BASALT_CAT(GATE_EDGE, g)(__VA_ARGS__)

#endif
