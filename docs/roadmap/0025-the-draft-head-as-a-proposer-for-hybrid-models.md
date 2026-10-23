---
status: pending
blocked-by:
date: 2026-10-23
---

# 0025 — The draft head as a speculative proposer for hybrid models

**Landed** (ADR-0006; diary 2026-10-23-13, G33 to G42): the head's convention, established by acceptance; an explicit checkpoint of
the whole sequence state; `HybridSpeculativeDecoding`, greedy and exact (78% of guesses accepted on the 0.8B, 70% on the 9B); a
two-position GEMV that reads each weight once; a verify pass that saves the state after its first token (no replay on
rejection) and carries the output projection for both positions; the head compiled into one region. Every piece is held to
greedy decoding's tokens.

## What is left

It is not yet faster: indicatively (INVALID), a 9B round costs about 2.2 decode steps where about 1.34 would beat chaining.

1. **A super-block two-position GEMV** for `q4_K`, `q5_K` and `q6_K`, in the shape of `gemv_q4_K_blk`, instead of the per-unit
   decoders (81 to 100 GB/s against 126 to 147 measured for the super-block forms).
2. **Rounds in one submission.** A round is a verify submission and one or two head submissions, each waited on; chaining puts
   eight decode steps in one. Joining the head to the verify pass on the device (the argmax and the gather are already kernels,
   `MetalDecodeChain+Tail.swift`) would make a round one submission.
3. **A valid race** against chained decoding on the 9B, once a quiet window exists. On the 0.8B, whose output projection is a
   third of a step, it is unlikely ever to pay.
