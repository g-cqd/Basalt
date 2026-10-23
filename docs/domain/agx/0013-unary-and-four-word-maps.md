---
status: draft
verified-on: M1 26B5101f, M2 Pro 26B5112a; AGX2 only
---

# 0013 Unary and four-word maps

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | Literal-only maps need no y load or scalar read in the executable. | xy_map_v1 permits only an x load before wait, initializes only r0, and refuses u6 reads. Scalar FP32/packed-FP16 scale bodies are30/36 bytes. The retained interface carrier still declares the historical scalar argument. | OBSERVED |
| 2 | Four-word maps use a bounded scaled index, one 128-bit load and store, and r4...r7. | xy_map4_v1 explicitly encodes index*4, mask15 raw-word I/O, an eight-word resource budget and full four-word liveness. Concrete bytes match the pinned reference. | REFERENCE-CHECKED |
| 3 | Both map profiles execute correctly with exact grids and guards. | KernelRace integer oracle and immutable-input/output guards; M1/M2 small and boundary cases, M2 through16777216 elements. FP16 packing handles eight values per wide thread. | HARDWARE-VERIFIED |
| 4 | Larger launch bounds cannot overflow the scaled 32-bit index. | At most16777216 raw words, or4194304 four-word lanes; the last addressed word is within the exact supplied byte count. Older profiles retain their65536-lane bound. | OBSERVED |
| 5 | Shorter code requires relocating metadata backwards. | Emitter retains at least the captured112-byte text allocation and updates logical text size, so short maps leave later offsets fixed. | OBSERVED |
| 6 | Native hardware address scaling removes the separate integer index multiply. | Explicit load/store s=2 forms match pinned-reference bytes; native forms use unscaled lane indices and cannot mix with pre-scaled forms. M2 one-million-element exact outputs and guards; FP32/FP16 bodies48/72 bytes. | HARDWARE-VERIFIED |
| 7 | A sealed, fully generated C256/S16 dense plan (Y=W*X, FP32) computes correctly in two forms: scalar (256 load/wait/FMA steps per thread, 8 register words) and four-channel blocked (64 steps, 12 words, X repacked [C/4,S,4]). | Instructions built from typed fields, byte-identical to independent pinned-reference assembly (Native/crates/agx/tests/dense_plan.rs); exact outputs on the integer oracle, guards intact, M2 Pro. Packed input is X then W in one buffer because the profile has two pointers; u6 carries raw integer 4096. Fixed shape only, no arbitrary-shape ABI. | HARDWARE-VERIFIED |
| 8 | These changes already prove a performance win or an independent two-argument metadata interface. | Neither: new performance comparisons remain pending; the captured interface/opaque metadata otherwise remain in use. | UNKNOWN |
