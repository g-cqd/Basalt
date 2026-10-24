---
status: pending
blocked-by:
date: 2026-10-23
---

# 0024 — A chunked delta rule for prefill

Priority: conditional, not an active parallel API project (component assessment, diary 2026-10-24-07).
The figures below are historical profiling, not a current loaded comparison or a bandwidth-limit proof.

The delta-rule kernel is a recurrence: a simdgroup walks every token of a chunk, so its 512-token prefill costs 1.5 ms a
layer (26.5 ms of a 206 ms chunk on the 0.8B) at about 7% of the memory roof. The chunked form (an intra-chunk triangular
solve and inter-chunk matrix products on the matrix units) trades the chain for GEMMs.

## What lands

A prefill variant of the kernel, held to the same oracle and tolerance as `MetalHybridKernelTests`, kept only if it
measures faster at 512 tokens in an A/B race in one process. Adoption also needs a paired exact-output
checkpoint comparison with TTFT and memory costs; the kernel-only result is insufficient.
