---
status: pending
blocked-by:
date: 2026-10-23
---

# 0025 — The draft head as a speculative proposer for hybrid models

**Landed** (ADR-0006, diary 2026-10-23-13): the head's convention, established by acceptance; an explicit checkpoint of the whole
sequence state; `HybridSpeculativeDecoding`, greedy and exact, accepting 78% of guesses on the 0.8B and 72% on the 9B.

## What is left, in the order it matters

1. **A verify pass that reads the weights once.** The two-token trunk chunk is a tiled GEMM over fp16 copies, two decode steps
   or more. A GEMV that multiplies two to four activation rows per weight read (a sink with several accumulators over the existing
   decoders) costs about one decode step.
2. **No replay on rejection.** The convolution and delta-rule kernels can write the state after the chunk's first token into the
   checkpoint's buffers as they pass it, so a rejected guess restores that copy instead of replaying a step.
3. **The head compiled.** One gated attention block, the `eh_proj` projection and the shared output projection as a region with
   its own cache slot, instead of the per-operation path.
4. **A valid race** against chained decoding on the 9B, where the head's output projection is a seventh of a step and the
   arithmetic says a round of about 1.3 decode steps yields 1.7 tokens. On the 0.8B, whose output projection is a third of a step,
   it is unlikely ever to pay.
