---
status: blocked
blocked-by: 0016, 0017
date: 2026-10-23
---

# 0020 — An AGX2 optimiser, only where measured

Once code can be read, rewritten and checked on the hardware, the compiler's output for Basalt's hottest kernels
can be improved by hand or by a peephole pass, and run through the edit-and-run path. Nothing lands on argument:
each rewrite needs a device-time measurement under the benchmark harness's load gate showing it is faster, and
the hardware-semantics harness showing it computes the same result.

## What lands

For each accepted rewrite, the before and after machine code, the measurement, and the equivalence check.
