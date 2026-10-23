---
status: accepted
date: 2026-10-23
---

# 0005 — A hybrid model compiles into the region, and its state is returned to, not rewound

## Context

Qwen3.5 interleaves gated delta-net blocks with gated, partially rotated attention. A delta-net block keeps no keys and
values: it keeps a short convolution history and, per value head, a matrix that every token rewrites. The compiled
decode and prefill path declined such a model by name, so it ran through the per-operation path at tens of milliseconds
a token. The host implementation (`GatedDeltaNet`) is the specification; the question was how a region should hold
state it rewrites, and what a stop token inside a chained batch should do to it.

## Decision

1. **State is a cache plane, not a value.** The cache owns two device buffers laid out as the host
   `RecurrentStateStore` is (`MetalKeyValueCache+Recurrent.swift`). A recurrent step lists them among its `writes`
   (`Source.recurrentConvolution`, `.recurrentDelta`), so the schedule orders two blocks' use of one buffer as it orders
   any other. An authority flag says which copy is current: `recurrentState` reads the device back when a region wrote
   last and treats the device as behind afterwards; a region uploads first when the host path wrote last.
2. **Four new graph operations, and nothing else that is new.** `convolution`, `l2Norm`, `deltaRule`, `querySplit`;
   `rope` gains `rotaryDimension`. The gated normalisation and both output gates are the existing `rmsNorm`, `silu`,
   `sigmoid` and `multiply`, folded as a feed-forward gate is. One lowering serves every block
   (`TransformerBlockLowering`, with `HybridBlockLowering.swift` as its extension), not a second copy.
3. **One kernel serves decode and prefill.** The token loop is inside the kernel and the state is read before and
   written after it. The delta rule runs a simdgroup per row of a head's matrix (rows never read one another), holds the
   row in registers, and stages a segment of tokens through threadgroup memory. It supports a key head of at most 128
   elements and a filter of 2 to 8 taps; `RecurrentKernelLimits` states this once and both the lowering and the Metal
   graph compiler refuse past it, because a graph can reach the compiler without the lowering.
4. **A state that cannot be rewound is returned to.** Each chained submission begins with a device copy of the state.
   A stop token inside a batch (which the host sees only afterwards) rewinds to that copy, truncates the key and value
   layers by the whole batch, and replays the kept steps through the single-step path, so the final state is the one an
   unbatched run leaves because the same code leaves it. The claim to the copy ends on a reset, a host write, an upload
   and any region that runs, and a chain is never started without somewhere to return to. A batch is sized to the key and
   value slots still free, under every eviction policy, because a batch that evicted has overwritten what a rewind needs.
5. **Speculative decoding over a recurrent state stays refused.**

## Consequences

- A Qwen3.5 checkpoint decodes chained and prefills compiled through the same machinery as every other model, with
  greedy text equal to llama.cpp's (0.8B Q8_0 and Q4_0, 2B Q4_K_M, 810-token prompt, 64 tokens).
- The recurrent state is fixed-size and a few tens of megabytes (19 MB for the 0.8B, 50 MB for the 9B), plus an equal copy
  once a generation chains; `residentByteCount` counts both.
- The compiled prefill unpacks every weight to fp16 per width, so a 9B hybrid's prefill is declined and runs on the host
  (roadmap 0023). A sliding-window cache no longer chains once full.
- The measurements, per kernel and against llama.cpp, are in `docs/diary/2026-10-23-11.md`; what remains is in roadmap
  0023 to 0025.
