---
status: blocked
blocked-by: a quiet, calibrated, lease-held end-to-end measurement window
date: 2026-10-23
---

# 0023 — Prefill a model whose unpacked weights do not fit

A compiled prefill region unpacked every quantised weight to fp16 for its tiled GEMM, once per chunk width: twice the parameter
count a width. Ornith-1.5-9B's 810-wide chunk asked 6.36 GB of a 6.36 GB budget and was declined, so its prompts ran on the host.

**Landed:** `PackedGEMM.metal`, a GEMM that decodes `q4_K` and `q6_K` blocks into its own tile, bit-identical to the unpacked one,
taken when the unpacked copies would not fit (diary 2026-10-23-12, G26 to G28). The 9B's chunks now compile and match the
per-operation path and llama.cpp. Each staging thread decodes a whole 32-weight sub-block (diary 2026-10-23-13), and the kernel
skips the multiplies of the tile padding past the chunk's last position (`GEMMParams.liveRows`; diary 2026-10-23-14, G44 to G46:
0.84 to 0.94x the time at the 9B's 143-position shapes, a ratio, INVALID absolute).

## What is left

A valid measurement of the 9B's prefill against llama.cpp, and a valid race of the 64- and 128-position tiles
(`MetalKernel.packedTileRows`; diary 2026-10-23-12, G31: the tall one lost at 143 positions and won 6% at 512; diary
2026-10-23-14, G46: with the padding skipped it loses at 143, 300 and 512; all INVALID).
Indicatively the packed GEMM runs at 2.4 to 3.2 TFLOP/s against llama.cpp's 3.6. `q6_K` no longer decodes what it drops.
