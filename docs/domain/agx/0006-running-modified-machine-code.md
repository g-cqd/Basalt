---
status: draft
verified-on: macOS 27.2 (26B5112a), Apple M2 Pro (applegpu_g14s); macOS 27.2 (26B5101f), Apple M1 (applegpu_g13g); macOS 26.7.1 (25G241), Apple M3 (applegpu_g15g)
---

# 0006 Running modified machine code

Machine code of one's own choosing runs on this GPU through public API, with no entitlement: compile a kernel
with the right signature, serialise its pipeline into a binary archive, edit the instructions in the archive,
and load the pipeline from it with `.failOnBinaryArchiveMiss` so that nothing is recompiled.

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | A pipeline loaded from an edited archive runs the edited instructions. | `axpy` (`y = fma(a, x, y) + 1.5`), one `fadd32` immediate changed to `3.0` at file offset `0x1E7E`: `[13.5, 25.5, 37.5, 49.5]` became `[15.0, 27.0, 39.0, 51.0]`, on the M2 Pro and on the M1, at the same file offset; and on the M3 in the AGX3 encoding (0007). | HARDWARE-VERIFIED |
| 2 | `.failOnBinaryArchiveMiss` guarantees the archive's code is used: a lookup miss is an error rather than a silent compile from the library. | Documented option; the patched result above could not have come from a recompile. | OBSERVED |
| 3 | No signature, entitlement or hash check rejects the edit. | Ad-hoc signed test binary; load succeeded. | HARDWARE-VERIFIED |
| 4 | An equal-length splice leaves later ranges fixed, but a checked emitter can grow a body in the two pinned envelopes now supported. | Domain/agx 0011: section/segment/container updates and relocated symbol tables, with M1/M2 execution of bodies up to 496 bytes. This is not a general archive-rewriting capability. | HARDWARE-VERIFIED |
| 5 | Registers, uniforms and buffer bindings an edited kernel may use are those the compiled kernel declared. | Not studied. | UNKNOWN |
| 6 | Each variant must be loaded in a fresh process: Metal serves a function's pipeline from the first one built in the process. | 0007, claim 11. | HARDWARE-VERIFIED |
