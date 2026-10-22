---
status: pending
blocked-by:
date: 2026-10-23
---

# 0017 — Hardware semantics for AGX2

The reference describes what an instruction does; this machine is the authority. Using the edit-and-run path of
domain/agx 0006, run each arithmetic form Basalt uses on chosen inputs (signed zero, subnormals, NaN payloads,
rounding ties, saturation, overflow) and compare with a Rust model of the instruction.

## What lands

A harness that splices an instruction sequence into a kernel shell, runs it, and checks the result; a table of
forms whose semantics are HARDWARE-VERIFIED; every disagreement with the reference written up as a finding.
