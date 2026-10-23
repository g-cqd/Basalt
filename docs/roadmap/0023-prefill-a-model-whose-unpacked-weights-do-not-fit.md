---
status: pending
blocked-by:
date: 2026-10-23
---

# 0023 — Prefill a model whose unpacked weights do not fit

A compiled prefill region unpacks every quantised weight to fp16 for its tiled GEMM, once per chunk width, so
residency is twice the parameter count a width. Ornith-1.5-9B's 810-wide chunk asks 6.36 GB of a 6.36 GB budget and is
declined; its prompts run on the host (143 tokens measured at 6.7 s against llama.cpp's 0.71 s).

## What lands

Either a tiled GEMM that dequantises in its staging (reading Q4_K and Q6_K blocks, not an fp16 copy), or a cache of
unpacked weights shared between widths, with a measured prefill of the 9B against llama.cpp.
