#ifndef BASALT_TILED_EPILOGUE_H
#define BASALT_TILED_EPILOGUE_H

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "Activation.h"
#include "TiledStaging.h"

// NEVER use thread_elements() here: it returns `thread storage_type &` (a value-deducing `auto` copies it, making the epilogue a silent no-op) with storage_type = the fragment's all 64 elements, and address-taking into acc[i][j] evicts the accumulator from registers (measured 1789 GFLOP/s ungated -> 644 with it) -- none of this shows up in a non-gated correctness test.
// The activation is compiled in (`silu_of` literally, not selected at runtime): a runtime branch here measured 2324/16384 elements off by 1.5e-08 against the elementwise kernel's constant-folded case 6 -- a gelu-gated feed-forward declines this fold by name instead.
#define GATE_PARAM0
#define GATE_PARAM1 device const float *G [[buffer(5)]],
#define GATE_PARAM(g) BASALT_CAT(GATE_PARAM, g)

#define GATE_WHOLEABLE0 true
#define GATE_WHOLEABLE1 false
#define GATE_WHOLEABLE(g) BASALT_CAT(GATE_WHOLEABLE, g)

#define GATE_EDGE0(v, rr, cc, cols) (v)
#define GATE_EDGE1(v, rr, cc, cols)                                               \
    (silu_of(G[(ulong)(rr) * (cols) + (cc)]) * (v))
#define GATE_EDGE(g, ...) BASALT_CAT(GATE_EDGE, g)(__VA_ARGS__)

#endif
