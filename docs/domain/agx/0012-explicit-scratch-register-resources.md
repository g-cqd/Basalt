---
status: draft
verified-on: M1 macOS 27.2 (26B5101f), M2 Pro macOS 27.2 (26B5112a); offline compiler 32023 g14s
---

# 0012 Explicit scratch-register resources

`xy_a_v3` retains the x/y/a pointer and exact-launch ABI, but explicitly requests eight general-register
words and permits scratch r3...r7. Index r1, pointer uniforms and every other bank remain protected.
This owns one additional metadata scalar in the two pinned envelopes, not a general metadata schema.

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | Main GPU metadata in this corpus has a FlatBuffer-shaped root/resource-table relationship. | Structurally followed vtable offsets and table field 0 in ten compiler captures and both live envelopes; no general schema or verifier implemented. | OBSERVED |
| 2 | Resource-table field 0 is the general-register word budget rounded up to four. | Ten sources with 1...64 extended loads: independently decoded highest general word 2...65, field values 4...68, all satisfy roundup(highest+1,4). Other correlations alone do not establish a universal role. | INFERRED |
| 3 | The compiler uses r3 with field 0 equal to 4, and higher register ranges with higher values. | Frozen source/images/metadata, independent pinned decoder listings and registers.tsv; e.g. the two-load case uses r3, the four-load case reaches r5 and has value 8. | REFERENCE-CHECKED |
| 4 | The explicit eight-word profile is accepted with scratch r3...r7 on the two pinned builds. | Typed bilinear-residual bodies, only resource word 0 changed from 4 to 8, same interface library and other resource declarations. 76 fresh-process guarded evaluations, 291884 exact output words. | HARDWARE-VERIFIED |
| 5 | Results distinguish scratch-word variants rather than merely repeating identical mathematics under another filename. | r7 main kernel computes fma(a,x*y,x+y); r3...r6 add distinct exact half-integer offsets before the final FMA. Complete arrays, images and sources retained. | HARDWARE-VERIFIED |
| 6 | Uninitialized scratch, partial aliases, discarded reads, r1/r8 access and implicit widening of older profiles refuse. | Scratch-profile tests and shared liveness/phase checks, widened to a bounded 16-bit half-register map. Existing v1/v2 acceptance is unchanged. | OBSERVED |
| 7 | A 46-byte scratch body can be safely installed through the old raw-entry splice merely because its size fits. | Negative test with an exact 46-byte body: old splice now also requires the four-word resource budget of both control and replacement. Sized scratch emission must use the metadata-aware emitter. | UNKNOWN |
| 8 | Only the intended metadata scalar changes beyond the already-owned relocation fields. | Independent structural read of old/new metadata; exact payload comparison finds one byte changing 4 to 8. Resource-field corruption is included in preimage refusal tests. | OBSERVED |
| 9 | This proves field 0 alone controls physical allocation, or that arbitrary counts, banks, parts and builds work. | No under-declared-resource execution was attempted; individual loader/allocation policy and other fields remain unresolved. Only values 4/8 and the explicit profiles are adopted in this emitter. | UNKNOWN |

Code/recipe: `Native/kernels/agx2/sized/README.md`. Offline evidence:
`Native/crates/agx/tests/resources`; live evidence: `Native/crates/agx/tests/hardware/scratch`.
No production engine integration or performance/energy claim follows.
