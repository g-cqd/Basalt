---
status: pending
blocked-by:
date: 2026-10-23
---

# 0019 — The neural-engine program format

What the neural engine executes is unknown here (domain/ane 0001, claims 7 and 8). Compile a minimal program
in process through `ANECompiler`, without the daemon, to obtain a compiled program on disk; describe its
container; then find whether a program edited after compilation is accepted and run.

## What lands

`Native/crates/ane`, a reader for the compiled-program container with tests over programs compiled for this
part, and domain/ane specifications for each fact established, including a negative result if the daemon
refuses edited programs.
