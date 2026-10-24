---
status: pending
blocked-by:
date: 2026-10-23
---

# 0025 — The draft head as a speculative proposer for hybrid models

Priority: **parked** by the component assessment in diary 2026-10-24-07. Correctness machinery stays;
no further draft tuning without a measured end-to-end target.

**Landed** (ADR-0006; diary 2026-10-23-13, G33 to G42): the head's convention, established by acceptance; an explicit checkpoint of
the whole sequence state; `HybridSpeculativeDecoding`, greedy and exact (78% of guesses accepted on the 0.8B, 70% on the 9B); a
two-position GEMV held to exact one-position arithmetic (some paths reread weights); a verify pass that saves the state after its first token (no replay on
rejection) and carries the output projection for both positions; the head compiled into one region. Every piece is held to
greedy decoding's tokens.

## What is left

It is not yet faster: indicatively (INVALID), a 9B round costs about 2.2 decode steps where about 1.34 would beat chaining.

1. **A second position that is cheap.** Reading each weight once was the wrong lever (diary 2026-10-23-13, G43): the 9B's verify
   pass costs 99 ms of device time against 46 for a decode step, 81 of it in the two-position GEMVs, whose cost is per position
   (decode, activation reads, issue), in the super-block form as in the per-unit one. What might work: the matrix units over an
   8-position tile (the packed GEMM's staging, padded to 8 rather than 64), or a decomposition that does the per-weight decode
   once into threadgroup memory and the per-position dot products from there.
2. **Rounds in one submission.** A round is a verify submission and one or two head submissions, each waited on; chaining puts
   eight decode steps in one. Joining the head to the verify pass on the device (the argmax and the gather are already kernels,
   `MetalDecodeChain+Tail.swift`) would make a round one submission.
3. **A valid race** against chained decoding if this work is resumed. `compare-loaded` permits paired shared-load evidence
   without waiting for a quiet window; strict quiet gates remain separate. Use validated prompts and retain exact full
   outputs, including the limitations on long-prompt 9B reference acceptance. Acceptance rate alone is not a speedup.
