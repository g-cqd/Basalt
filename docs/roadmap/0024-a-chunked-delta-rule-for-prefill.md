---
status: pending
blocked-by:
date: 2026-10-23
---

# 0024 — A chunked delta rule for prefill

The delta-rule kernel is a recurrence: a simdgroup walks every token of a chunk, so its 512-token prefill costs 1.5 ms a
layer (26.5 ms of a 206 ms chunk on the 0.8B) at about 7% of the memory roof. The chunked form (an intra-chunk triangular
solve and inter-chunk matrix products on the matrix units) trades the chain for GEMMs.

## What lands

A prefill variant of the kernel, held to the same oracle and tolerance as `MetalHybridKernelTests`, kept only if it
measures faster at 512 tokens in an A/B race in one process.
