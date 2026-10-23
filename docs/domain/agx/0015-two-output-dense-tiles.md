---
status: draft
verified-on: M2 Pro (g14s), macOS 27.2 (26B5112a); no M1/M3 execution
---

# 0015 Two-output dense tiles

This is an experimental, sealed C256/S16 FP32 plan, not a production backend optimization. Each
thread computes `Y[o,2*t]` and `Y[o,2*t+1]` with two accumulators and one shared four-weight load
per channel block. Input is the same `X[64,16,4]` followed by `W[256,256]` used by the blocked
one-output plan. Output remains ordinary `Y[256,16]`.

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | The generated body is 250 bytes and requests 20 general-register words. | `c256s16_tiled2_loop`, independent pinned applegpu assembly in golden-agx2-dense.py, dense_plan test; byte-exact golden SHA-256 99fb2795d4d229753220ba428947c66c7925d91671a4059ea83b6bf09f36acee. r17 is the highest used word. | REFERENCE-CHECKED |
| 2 | Two-output tiling reduces issued weight-load bytes, not arithmetic work. | Static count: 2048 threads × 64 blocks × 16 bytes = 2 MiB weight loads, versus 4 MiB for 4096 one-output threads. Activation loads stay 4 MiB. Each output still takes 256 ordered FMAs; total 1048576 FMAs. These are issued load bytes, NOT measured DRAM traffic. | OBSERVED |
| 3 | The two accumulators must not overlap the execution-mask register r0l. | Initial prototype accumulated in r0 and failed at output 0. Moving only that accumulator and its uses/store to r1 made the original case pass. r16 holds the second result. The new decode-based regression test rejects arithmetic writes to r0 in every looped dense plan. | HARDWARE-VERIFIED |
| 4 | The two-output plan needs an 8x256 grid, not 16x256. | t=0..7 selects adjacent positions 2t and 2t+1. Its validator rejects width 16; the original one-output validator still rejects width 8. Four rows of eight threads make a full 32-lane SIMD group on this part, versus two rows of sixteen for the one-output plan. | OBSERVED |
| 5 | The loop, layout, shared weights and stores produce the integer oracle's outputs with guards intact. | test_packed_tiles_and_matched_compiler_controls: seeds 0/1/17/255, resident, batch3 and copy/run; four routes, 48 checked records. Smoke evidence additionally covers 16 route/mode cells, two samples each. | HARDWARE-VERIFIED |
| 6 | A matched compiler control exists for both tile widths. | densePackedOne / densePackedTwo in KernelRace/kernels.metal use identical packed buffers, shape, grid, threadgroup policy, scalar offset and per-output FMA order. Both pass the same host oracle. Apple's compiler still chooses its own schedule/register allocation. | HARDWARE-VERIFIED |
| 7 | The generated tile is faster than compiled Metal or the one-output plan. | No calibrated comparison. Load was roughly 8–12 during this work; smoke deliberately nulls timings. The earlier sequential-worker “3.56x” claim in diary 03 was withdrawn. | UNKNOWN |
| 8 | The plan works over arbitrary FP32 values, arbitrary shapes, or other GPUs/builds. | Tests use integer inputs/weights 1...2 and exact partial sums <=1024, fixed C256/S16. No broad floating-point, M1 or M3 execution evidence in this increment. | UNKNOWN |

## Address and resource contract

For block b=0..63 and lane j=0..3:

- First X vector starts at `64*b + 8*t`; second at `64*b + 8*t + 4` (word offsets).
- W starts at `4096 + 256*o + 4*b`.
- Y stores at `16*o + 2*t` and the next word.

Thus X ends at word 4095, W at word 69631 and Y at word 4095. Each vector address is 16-byte
aligned. `r2` steps by 64 until it is >=4096; `ult`, not `nseq`, terminates every lane. `r0l`
is reserved for the loop frame; r1/r16 retain the two FP32 sums without cache hints. The first
weight use has no discard hint; only the last use discards it. Resource field semantics beyond
the explicit 20-word request remain inferred as described in 0012.

## Reproduce without publishing performance

```
cd basalt
bash Benchmarks/KernelRace/build.sh /tmp/NEW_ASSETS
cd Benchmarks/KernelRace
KERNEL_RACE_ASSETS=/tmp/NEW_ASSETS python3 -m unittest -v \
  test_race.WorkerTests.test_packed_tiles_and_matched_compiler_controls
python3 race.py smoke --assets /tmp/NEW_ASSETS --workload dense \
  --routes agx-dense4-loop-f32,agx-dense-tiled2-f32,metal-dense4-f32,metal-dense-tiled2-f32 \
  --output /tmp/NEW_SMOKE.json
```

Evidence: `Native/crates/agx/tests/hardware/tiled2/m2pro-26B5112a/smoke.json` and the adjacent
README. New route `agx-dense-tiled2-f32` is opt-in for dense research, not selected by the engine.
`metal-f32` remains a general runtime-width baseline; it cannot isolate instruction-generation
quality from specialization/layout. Use the packed controls for that comparison.

## What to measure next

Hypothesis: reducing weight-load instructions and adding an independent accumulator may help;
higher register pressure (12 to 20 words), extra address work and lower thread count may instead
hurt. A quiet, lease-held, calibrated interleaved KernelRace comparison is required before a
speed or energy claim. Then inspect GPU counters / generated control assembly to distinguish
load latency, arithmetic dependency chains and occupancy. No bottleneck is assigned from source
or from noisy command-buffer clocks alone. Keep packing/setup outside-kernel costs visible;
this is not evidence that a production GEMM or inference step is faster.

## User-requested provisional comparison (not a validated benchmark)

At 2026-10-23 17:31 +0200, nine rotating/alternating rounds, 32 dependent resident dispatches per
sample, two batch warmups, one persistent process per route. A short machine lease was held and
released. Load before/after was 5.38, thermals nominal; no 90-second soak or current calibration.
All outputs/guards passed. Evidence is `tests/hardware/tiled2/m2pro-26B5112a/diagnostic-20261023T1731.json`
under the AGX crate, explicitly **INVALID-diagnostic-only**.

GPU command-buffer time divided by 32, median (IQR), microseconds per evaluation:

- General runtime-width Metal: 30.6 (10.9).
- Packed one-output Metal control: 20.9 (3.7); generated AGX: 32.7 (9.2).
- Packed two-output Metal control: 24.0 (3.3); generated AGX: 46.8 (26.8).

Thus this diagnostic run does not even suggest a win for the generated tile: it was slower than its
matched control and its one-output predecessor. The spread is large; do not promote these samples
to calibrated performance claims. Packing/setup are excluded. Command-buffer clocks include more
than ALU execution; they do not establish why the generated code lost. Next: inspect matched control
assembly/resources and capture stalls/occupancy before choosing a schedule or allocation change.
