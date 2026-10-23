---
status: pending
blocked-by:
date: 2026-10-23
---

# 0022 — Write focused AGX2 kernels

The goal is to author Basalt's focused compute kernels directly, not merely inspect compiler output or
edit constants. The first bounded step works: typed arithmetic assembly, two `.agx` examples, exact
code-region replacement, and complete M1/M2 Pro correctness captures (domain/agx 0009).

## Next implementation boundary

Own a complete small elementwise kernel body: typed thread-index reads, loads/stores and completion,
with explicit waits and verified resource bindings, followed by register-liveness/hazard validation.
Keep an independently checked host oracle, exact-size buffers, and original compiler code as a control.
A copied opaque I/O prologue is not an owned memory ISA and must not be presented as one.

Then separate pipeline metadata from the executable body, establish which descriptors are required,
and grow code safely with symbol/offset/resource updates rather than relying on a fixed 14-byte slot.
Only after those boundaries are verified should this become a production runtime compilation path.

## Acceptance

A focused kernel is expressed entirely through typed instruction construction, not copied executable
bytes. On M1/M2, both data and guard-buffer checks agree with the independent oracle over boundary
sizes and adversarial values. ABI, address arithmetic, waits, buffer lengths and resource declarations
are mechanically checked. Any claimed benefit is measured against the existing kernel under the
measurement rules, including energy; correctness alone does not establish an optimisation.

AGX3 remains roadmap 0018. ANE instruction/configuration decoding and executable loading remain 0019;
the explicit precompiled route's refusal is not worked around with privilege or security changes.
