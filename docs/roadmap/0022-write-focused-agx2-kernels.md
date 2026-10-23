---
status: pending
blocked-by:
date: 2026-10-23
---

# 0022 — Write focused AGX2 kernels

The goal is to author Basalt's focused compute kernels directly, not merely inspect compiler output or
edit constants. The first bounded step works: typed arithmetic assembly, two `.agx` examples, exact
code-region replacement, and complete M1/M2 Pro correctness captures (domain/agx 0009).

## Complete-body increment

The complete small elementwise body is now authored through typed thread-index, device-I/O, wait,
arithmetic and completion instructions (domain/agx 0010). The scoped xy_a_v1 profile checks bindings,
protected registers, pending loads, conservative half-alias liveness, stores, exact code size and launch
lengths. Guarded M1/M2 captures cover 19 boundary counts and four scalar values: 587998 exact outputs
including controls, plus actual controlled-negative GPU writes that the live checker catches.

This remains one fixed envelope, not arbitrary resource/scheduling validation. Exceptional numerics,
new address modes and expanded register declarations still need their own evidence.

## Next implementation boundary

Separate pipeline metadata from the executable body, establish which descriptors are required,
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
