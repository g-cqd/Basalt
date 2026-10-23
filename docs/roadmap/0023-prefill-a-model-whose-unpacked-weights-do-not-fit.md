---
status: blocked
blocked-by: a quiet machine to measure on, which the user's priority for kernel research does not currently leave
date: 2026-10-23
---

# 0023 — Prefill a model whose unpacked weights do not fit

A compiled prefill region unpacked every quantised weight to fp16 for its tiled GEMM, once per chunk width: twice the parameter
count a width. Ornith-1.5-9B's 810-wide chunk asked 6.36 GB of a 6.36 GB budget and was declined, so its prompts ran on the host.

**Landed:** `PackedGEMM.metal`, a GEMM that decodes `q4_K` and `q6_K` blocks into its own tile, bit-identical to the unpacked one,
taken when the unpacked copies would not fit (diary 2026-10-23-12, G26 to G28). The 9B's chunks now compile and match the
per-operation path and llama.cpp.

## What is left

A valid measurement of the 9B's prefill against llama.cpp, and the kernel made worth measuring: each row tile decodes the same
weights again (amortise over a taller tile, or decode a slice once into memory shared across row tiles), and `q6_K` decodes
twice what it keeps.
