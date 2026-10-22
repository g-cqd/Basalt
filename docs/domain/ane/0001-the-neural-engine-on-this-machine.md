---
status: draft
verified-on: macOS 27.2 (26B5112a), Apple M2 Pro
---

# 0001 The neural engine on this machine

Where the neural engine's programs come from and what is known of their path to the hardware. The
earlier findings are from decompiling `/usr/libexec/aned` with REA (diary `2026-10-22-01`).

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | This part's neural engine is named `H14S`, the same generation and variant as the GPU's `g14s`. | The e5rt bundle cache, keyed by OS build, writes `…/26B5112a/<hash>/<hash>.bundle/H14S.bundle`; that the directory names the engine and not another target is a reading of the name. | INFERRED |
| 2 | The compiler, the client and the services are `ANECompiler`, `AppleNeuralEngine`, `ANEServices` and `Espresso`, private frameworks in the dyld shared cache; `ANECompiler` extracts to a 73 MB image with `ipsw dyld extract`. | `ipsw dyld info --dylibs`; extraction. | OBSERVED |
| 3 | Real-time task submission is gated by an entitlement checked in the daemon (`_ANEXPCServiceHelper allowRestrictedAccessFor:`). | Decompilation of `aned` (SHA-256 `9b9c25b2…`). | OBSERVED |
| 4 | Swapping weights without a recompile goes through `createProgramInstanceWithWeights:` behind `loadModelNewInstance:`; the daemon has no `mapMutableWeights`. | Same decompilation. | OBSERVED |
| 5 | `prepareChainingWithModel:` is not gated. | Same decompilation. | OBSERVED |
| 6 | A compile that fails with no detail is usually a full disk. | Reproduced while the disk was full; recovered when space was freed. | OBSERVED |
| 7 | Where the daemon keeps compiled programs, and their format. | No compiled program in any cache readable by this user; the e5rt cache holds empty `main_bnns` directories. | UNKNOWN |
| 8 | Whether an edited compiled program would run, as an edited GPU kernel does. | Not attempted. | UNKNOWN |
