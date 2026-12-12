---
status: done
blocked-by:
date: 2026-10-22
---

# 0003 — Read model JSON through the tape parser

**Closed without a change: measured, and not worth a dependency.**

`BasaltText` reads `tokenizer.json` through AemiJSON's tape because that file is 17 MB, where the cascading
`JSONDecoder` took 6.87 s against 0.32 s. `BasaltFormats` reads three much smaller files through the same
cascade (`config.json`, `tokenizer_config.json`, the safetensors header).

A probe decoding a safetensors-shaped header through the current `JSONValue` strategy, release build, on a
machine at load 47 to 76 (so an upper bound):

| Tensors | Header | Median |
|---|---|---|
| 300 | 34 KB | 4.2 ms |
| 1,000 | 115 KB | 17.8 ms |
| 3,000 | 353 KB | 51.3 ms |
| 10,000 | 1,185 KB | 164.5 ms |

A 70B 4-bit MLX model has about 2,000 tensors: roughly 35 ms of a load that takes seconds.

**The first version of this entry also argued that the tape would make AemiJSON a dependency of every format
client.** AemiJSON is g-cqd's, and the white paper's dependency rule makes that no cost, so the argument is
withdrawn. The measurement stands alone: there is no time to save at these sizes.

Reopen if a header past 10,000 tensors becomes common, or if `BasaltFormats` gains a reader of a file in the
tens of megabytes. At that point adopting the tape in `BasaltFormats` is free of any dependency objection.
