---
status: done
date: 2026-10-22
---

# 0005 — Adopt Abysm for the Objective-C bridges, if it costs nothing

`CBasaltANE` sends messages through hand-cast `objc_msgSend`, with no check that a selector still has the
signature it was cast to, and `MPSGraphPlacement` wrote `allowedComputeDevices` through unchecked KVC.

## Resolution

Adopted `Abysm` (`b5b5ee0`, which now ships verified `RuntimeClass`/`RuntimeMethod`/`RuntimeAction` plus
direct `IMP` fast paths in `CAbysm`):

- `BasaltMPSGraph` (`MPSGraphPlacement.swift`) now resolves `-[MPSGraphCompilationDescriptor setAllowedComputeDevices:]` (`v@:Q`) and `-[MPSGraphCompilationDescriptor allowedComputeDevices]` (`Q@:`) once through `Abysm` instead of `class_getProperty` + unchecked KVC `setValue:forKey:`.
- `BasaltANE` (`ANERuntimeContract.swift` + `ANERuntime.swift`) audits every private Objective-C class and selector that `CBasaltANE` calls (`_ANEInMemoryModelDescriptor`, `_ANEInMemoryModel`, `_ANERequest`, `_ANEIOSurfaceObject`, `_ANEClient`, `IOSurfaceSharedEvent`, `_ANESharedWaitEvent`, `_ANESharedSignalEvent`, `_ANESharedEvents`) once at probe time via `Abysm`, recording all resolutions in `RuntimeAccess.resolutions` as the ADR-0002 drift canary while preserving zero-overhead direct `objc_msgSend` / `doEvaluateDirectWithModel:` in the 89 µs hot path.
