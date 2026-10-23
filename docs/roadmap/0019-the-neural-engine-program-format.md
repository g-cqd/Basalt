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
  evidence of edited-code rejection through every route. No execution-setting changes are proposed.
- First controlled scalar-field differential: 21 offline captures, three targets, binary16 fields on
  h13g/h14g and expanded binary32 on h15g. Unit-scalar controls prevent treating fixed offsets as a decoder.
- Ordinary-JIT scalar multiply: 73,728 outputs captured on M1/M2 Pro/M3, all bit-equal to an independently
  checked nearest-away model over the tested normal domain. This is not an instruction-level semantics
  result and does not change the frozen host oracle (domain/ane 0004).
- Dense operand layout (domain/ane 0006) and dense task text (domain/ane 0007): a Rust generator reproduces the
  408-byte task text of 266 compiled 1x1-convolution shapes byte for byte (rules held out 48/48 on fresh shapes;
  the cost-estimate word 0x14 and the meaning of every word remain unknown; I/O-name order is an input).
  Nothing generated is executed, because the system refuses edited programs.
- JIT lifecycle/capture limits and complete REA evidence recorded in domain/ane 0005. JIT executable
  capture, opcode boundaries and edited-code execution remain open.
