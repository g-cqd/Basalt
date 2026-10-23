---
status: accepted
date: 2026-10-23
---

# 0006 — A hybrid model speculates with its own draft head, and undoes a rejected guess from a checkpoint

Supersedes point 5 of ADR-0005 ("speculative decoding over a recurrent state stays refused") for the draft head a Qwen3.5
checkpoint carries. The general `SpeculativeDecoder`, which pairs two whole models, still refuses a recurrent state.

## Context

A Qwen3.5 checkpoint ships `nextn_predict_layers` blocks after its trunk: a multi-token-prediction head that, from the trunk's
state at position `p` and the token at `p + 1`, predicts the token at `p + 2`. Speculating with it verifies two tokens per trunk
pass. Two things stood in the way: nothing said how the head's inputs are read, and a recurrent state cannot be cut back when a
guess is wrong.

## Decision

1. **The head's convention is fixed by acceptance.** Embedding half first, the trunk's state after its final normalisation: 80
   of 118 proposals accepted on the 0.8B, 53 reading the residual stream instead, 2 (chance) with the halves swapped.
   `MetalHybridDraftHeadTests` asserts the gap, so a head built on another convention fails.
2. **A rejected guess is undone from an explicit checkpoint.** `RecurrentStateRewinding.saveCheckpoint()` copies the whole
   sequence state (recurrent planes, consumed count, every key/value layer's length) before a round; `restoreCheckpoint()`
   returns to it, and the one kept token is replayed. It is a separate copy from a chained batch's snapshot, so neither
   overwrites the other; a reset ends it, and an eviction since the save refuses the restore.
3. **Greedy only, and exact.** `HybridSpeculativeDecoding` emits only the trunk's argmax over the context before each token, so
   its tokens are greedy decoding's by construction; the tests hold it to that on the 0.8B and the 9B, with a stop inside a run.
4. **Opt-in, and not yet adopted for speed.** It is an API beside `TokenStream`, not a path generation takes by itself.

## Consequences

- It is not yet faster, and is not claimed to be. A round costs a two-token trunk pass, a head pass and, on rejection, a restore
  and a replayed step. The compiled two-token chunk runs the tiled GEMM over fp16 weights, at least two decode steps' worth of
  bytes; the head runs on the per-operation path, and its output projection is the trunk's 248k-row matrix (a third of a 0.8B
  step, a seventh of a 9B one). Roadmap 0025 lists what would make it pay, and none of it can be measured until a quiet window.
- Acceptance on the long prompt's continuation: 28 of 36 (0.8B, 64 tokens), 13 of 18 (9B, 32 tokens).
