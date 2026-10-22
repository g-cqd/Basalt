---
status: pending
blocked-by:
date: 2026-10-23
---

# 0019 — The neural-engine program format

Capture a minimal program in process through `ANECompiler`, describe its container, then establish whether
an edited program is accepted and run. The capture/container portion has landed; executable payloads remain
opaque and edited-code execution is unresolved.

## What lands

`Native/crates/ane`, a reader for the compiled-program container with tests over programs compiled for this
part, and domain/ane specifications for each fact established, including a negative result if the daemon
refuses edited programs.

## Progress

- Direct `ANECCompile` captured HWX on M1, M2 Pro and M3; directory keys require trailing slashes.
- `Native/crates/ane` and `anedump` parse headers, bounded commands, segments/sections, inline notes and symbols.
- 27 local captures (nine programs, three targets), two remote captures, independent Python goldens and seven
  Rust regression tests; formatting, Clippy and release tests on all three machines.
- `docs/domain/ane/0002` and `0003` specify the evidence and unknowns.
- The explicit precompiled route refuses even the original program on every tested machine. This is NOT
  evidence of edited-code rejection through every route; normal JIT execution and controlled payload
  differential/semantics experiments remain to investigate. No execution-setting changes are proposed.
