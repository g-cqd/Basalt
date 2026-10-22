---
status: pending
blocked-by: 
date: 2026-10-22
---

# 0001 — Deepen the neural engine surface from the shipped binaries

`CBasaltANE` drives four classes: `_ANEInMemoryModelDescriptor`, `_ANEInMemoryModel`, `_ANERequest` and
`_ANEIOSurfaceObject`. On 26B5112a the framework registers 39 `_ANE*` classes and `aned` carries a patch
manager, a Mach-O patcher and a program cache. What exists is listed; what helps is not yet measured.

## Candidates, each a claim to probe

- `-[_ANEInMemoryModel mapIOSurfacesWithRequest:cacheInference:error:]`: **works, no measurable gain.**
  On 26B5112a it returns YES for a compiled model and a mapped evaluate returns the right bytes. Mapped and
  unmapped requests alternated in one loop (order flipped each iteration), best of 5 rounds of 400
  evaluations, six process runs: the unmapped/mapped ratio was 1.09, 1.00, 0.85, 1.18, 0.78, 0.88, with
  evaluates at 156 to 206 µs on a loaded machine. The spread is larger than any effect, so it is not
  adopted. Reopen on a quiet machine: `Scripts/probes/ane-map-iosurfaces.m`.
- Weight swapping without a recompile. The daemon has **no** `mapMutableWeights…` server method; its
  mechanism is `-[_ANEProgramForLoad createProgramInstanceWithWeights:modelToken:qos:…]` behind
  `-[_ANEServer loadModelNewInstance:options:modelInstParams:qos:withReply:]` — a new weight *file set*
  loaded into an already-compiled program. The client-side `mapMutableWeights…` selectors on
  `_ANEClient` exist in the framework but no daemon method answers them; probe what actually happens
  before investing.
- `_ANEChainingRequest` (loopback input and output symbols): whether consecutive evaluations can chain
  without the host.
- `_ANESharedEvents` / `requestWithInputs:…sharedEvents:`: whether a request can wait on and signal an
  event a Metal command buffer also uses.
- `-[_ANEClient beginRealTimeTask]`, `evaluateRealTimeWithModel:…`: **refused, and not adoptable.**
  `aned` gates `beginRealTimeTaskWithReply:` and `endRealTimeTaskWithReply:` (and even `echo:`) on the
  restricted XPC connection behind `_ANEXPCServiceHelper allowRestrictedAccessFor:`, which reads
  `valueForEntitlement:` on the connection. Real-time scheduling needs an entitlement this engine does
  not hold; verified by decompiling the gate in `/usr/libexec/aned` on 26B5112a.

## What lands

For each candidate that works: a probe test, an adoption behind `ANERuntime`'s availability check, the
measurement, and a row in ADR-0002 with the build that verified it. For each that does not: the
refusal, recorded in the diary.

Verified by decompiling `/usr/libexec/aned` (arm64 slice, SHA-256
9b9c25b2f6a97066b62f02564488f23a4a81b52d7ca0764ab594b7e437679190) on 26B5112a; see the diary for
2026-10-22. Nothing here is adopted: ADR-0002 requires a probe that exercises a capability before it
enters the ledger.
