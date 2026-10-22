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

- `-[_ANEInMemoryModel mapIOSurfacesWithRequest:cacheInference:error:]`: whether mapping once removes
  per-evaluate cost from the 89 µs dispatch.
- `-[_ANEClient mapMutableWeightsForModel:andProcedure:mappedWeightsBuffer:size:error:]` and
  `syncMutableWeights…`: whether weights can change without a recompile, and what a program must declare
  for it.
- `_ANEChainingRequest` (loopback input and output symbols): whether consecutive evaluations can chain
  without the host.
- `_ANESharedEvents` / `requestWithInputs:…sharedEvents:`: whether a request can wait on and signal an
  event a Metal command buffer also uses.
- `-[_ANEClient beginRealTimeTask]`, `evaluateRealTimeWithModel:…`: whether real-time evaluation is
  available without an entitlement and changes latency or its spread.

## What lands

For each candidate that works: a probe test, an adoption behind `ANERuntime`'s availability check, the
measurement, and a row in ADR-0002 with the build that verified it. For each that does not: the
refusal, recorded in the diary.
