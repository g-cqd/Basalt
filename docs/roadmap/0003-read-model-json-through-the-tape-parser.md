---
status: done
blocked-by:
date: 2026-10-22
---

# 0003 — Read model JSON through the tape parser

**Closed without a change: measured, and not worth a dependency.**

`BasaltText` reads `tokenizer.json` through ADJSON's tape because that file is 17 MB, where the cascading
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

A 70B 4-bit MLX model has about 2,000 tensors: roughly 35 ms of a load that takes seconds. Adopting the tape
in `BasaltFormats` would also make the ADJSON graph a dependency of every client of the format loaders,
against ADR-0003's zero external packages for a client that does not read text.

Reopen if a header past 10,000 tensors becomes common, or if `BasaltFormats` gains a reader of a file in the
tens of megabytes.
