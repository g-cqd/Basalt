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

## Sized-body increment

The xy_a_v2 profile now allows 64 instructions/512 body bytes with the same resource checks. A bounded
emitter owns the necessary container/range updates over two immutable captured envelopes. Shorter and
40...496-byte bodies pass guarded M1/M2 execution; a retained precompiled identity/interface library
removes caller-side MSL source compilation and add-pipeline/serialize archive generation from this path.
Opaque metadata/hash payloads remain captured, and compiler statistics may be stale (domain/agx 0011).

## Explicit scratch-resource increment

The xy_a_v3 profile now owns one further resource scalar (4 to 8 general words) and permits scratch
r3...r7 without widening v1/v2. Compiler-pressure captures support the field role; guarded M1/M2
execution validates the bounded profile, not a general schema (domain/agx 0012). A legacy same-size
splice cannot silently adopt the larger requirement.

## Racing the routes

Benchmarks/KernelRace runs one exact kernel through CPU, vDSP, compiled Metal, direct AGX2 and the
ordinary ANE JIT, correctness-gated and interleaved under bench.py's gates. First valid result (M1
26B5101f, one 16 KiB scale): the CPU wins, batching is the GPU's ~23x lever, AGX ties compiled Metal
while still loading the bootstrap ABI's unused y, the ANE costs ~180 us per resident call. Next:
an ABI without the unused load, size sweeps for crossover points, bandwidth- and compute-bound
kernels, ANE at matmul/convolution shapes, net energy, and a valid M2 Pro run.

## Unary/wide maps and heavier ANE execution

Implemented: literal-only x-load maps, four-word vector I/O and checked index scaling, runtime size
selection through16M elements, compiler half8 controls, dense256 CPU/BLAS/Metal/MPS controls and
ordinary ANE rank-2 matmul/1x1 convolution. Both dense ANE routes agree with the integer oracle
through1M elements locally. Exported MIL/weight bundles support the next machine-code investigation.
The old scalar binding remains in the metadata identity carrier; only its executable use is removed.
Sealed AGX C256/S16 dense plans now use packed [X,W] in the two-pointer carrier; all other dense
shapes remain explicitly refused, never replaced by scale.
Long-window energy diagnostics also remain zero with the current PMP mapping; energy needs channel
mapping/unit investigation, not simply longer windows. No net-energy claim is adopted.

## Next implementation boundary

Generalize pipeline metadata from the executable body, establish which descriptors are required,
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

Hardware loops (domain/agx 0014): the sealed dense plans now have looped forms using the compiler's
`if`/`while` execution-mask frame, 150 and 174 bytes against 10.8 and 4.3 KiB, verified on the M2 Pro
against the integer oracle. Not yet run on M1 or M3; the performance comparison awaits a quiet window.

Two-output tiling (domain/agx 0015) now reuses weights across adjacent sequence positions. Its 250-byte
body requests 20 register words and passes guarded M2 Pro correctness. Packed one-/two-output MSL
controls now match the layouts and launch policy. Issued weight-load bytes halve; actual DRAM traffic,
occupancy effects and a speed advantage over these matched controls are still unmeasured.
