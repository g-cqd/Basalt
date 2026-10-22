---
status: draft
verified-on: macOS 27.2 (26B5112a), Apple M2 Pro; macOS 27.2 (26B5101f), Apple M1; macOS 26.7.1 (25G241), Apple M3
---

# 0001 The neural engine on this machine

Where the neural engine's programs come from and what is known of their path to the hardware. The
earlier findings are from decompiling `/usr/libexec/aned` with REA (diary `2026-10-22-01`).

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | The ordinary ANE runtime reports this part as `h14s`; an e5rt cache directory spells it `H14S`. | `_ANEDeviceInfo.aneSubTypeAndVariant` in `ane-run-hwx.m` (0002); earlier cache-name inference now corroborated by the runtime. This does not equate ANE instructions with the GPU's `g14s`. | OBSERVED |
| 2 | The compiler, the client and the services are `ANECompiler`, `AppleNeuralEngine`, `ANEServices` and `Espresso`, private frameworks in the dyld shared cache; `ANECompiler` extracts to a 73 MB image with `ipsw dyld extract`. | `ipsw dyld info --dylibs`; extraction. | OBSERVED |
| 3 | Real-time task submission is gated by an entitlement checked in the daemon (`_ANEXPCServiceHelper allowRestrictedAccessFor:`). | Decompilation of `aned` (SHA-256 `9b9c25b2…`). | OBSERVED |
| 4 | Swapping weights without a recompile goes through `createProgramInstanceWithWeights:` behind `loadModelNewInstance:`; the daemon has no `mapMutableWeights`. | Same decompilation. | OBSERVED |
| 5 | `prepareChainingWithModel:` is not gated. | Same decompilation. | OBSERVED |
| 6 | A compile that fails with no detail is usually a full disk. | Reproduced while the disk was full; recovered when space was freed. | OBSERVED |
| 7 | A compiled program can be captured without finding the daemon's cache. | Direct `ANECCompile` succeeded on M1, M2 Pro and M3; HWX container and reader in 0002–0003. The daemon's private cache location remains unresolved. | OBSERVED |
| 8 | Whether an edited compiled program would run, as an edited GPU kernel does. | The explicit precompiled route refuses even an untouched captured program on all three machines (0002). Edited-code execution through the normal JIT route has not been tested. | UNKNOWN |
