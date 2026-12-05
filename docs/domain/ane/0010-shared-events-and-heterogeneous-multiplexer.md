---
status: reviewed
verified-on: Apple M3 (h15g ANE, g15g 10-core GPU, 4 P-core AMX, macOS 27.2.1 26B131)
---

# 0010 Hardware Metal↔ANE Shared Events (`_ANESharedEvents`) & Heterogeneous Multiplexing

Documents the zero-CPU-wait hardware event bridge between Metal GPU command queues and Apple Neural Engine (`h15g`), plus simultaneous CPU AMX + Metal GPU + ANE matrix multiplexing on Apple M3.

## Claims

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | `IOSurfaceSharedEvent` bridges cleanly to `MTLSharedEvent` via `-[MTLDevice newSharedEventWithMachPort:]` (`+1` owned) and orders GPU → ANE → GPU execution in firmware | Live test `ANESharedEventAndMultiplexerTests` on `26B131`: ANE submitted before GPU `cb1` waited until `cb1` wrote to zero-copy `IOSurface` and signaled `waitEvent = 1`, then signaled `signalEvent = 1` waking GPU `cb2` on queue 2 | HARDWARE-VERIFIED |
| 2 | `_ANESharedSignalEvent` `eventType = 0` signals in ANE firmware on `26B131`, and `_ANERequest.completionHandler` must be non-NULL when `sharedEvents` is attached | Probed `eventType` `0..5` on `26B131`; `NULL` `completionHandler` segfaults `ANEServicesThread`, while non-NULL block + `eventType = 0` succeeds with ~318 µs round-trip | HARDWARE-VERIFIED |
| 3 | Producer and consumer Metal command buffers bracketing an ANE shared-event eval must live on distinct `MTLCommandQueue` instances | Single-queue FIFO ordering stalls `cb1` behind `cb2`'s wait; two queues complete in <1 ms (`ANESharedEventAndMultiplexerTests`) | HARDWARE-VERIFIED |
| 4 | On Apple M3, simultaneous ANE (`h15g`, `6.92 TFLOP/s` FP16 / `9.71 TOPS` INT8) + Metal GPU (`2.83 TFLOP/s`) + CPU AMX (`1.22 TFLOP/s` FP32) reaches `6.53–7.22 TFLOP/s` (`2.31×–2.55×` GPU alone) | Standalone M3 hardware benchmark on `512 × 2048 × 2048` FP16 and `512 × 4096 × 2048` INT8; column-split numerical parity verified against `ReferenceBackend` (`maxErr < 0.02`) in `MultiplexedComputeBackend` + `ANEMatrixLane` | HARDWARE-VERIFIED |

## Implementation

- `Sources/CBasaltANE/CBasaltANE.m` (`basalt_ane_shared_event_pair_create`, `basalt_ane_model_evaluate_async_events`)
- `Sources/BasaltANE/Runtime/ANESharedEventPair.swift`
- `Sources/BasaltANE/Runtime/ANEFullTransformerProgram.swift` & `ANEFullTransformer.swift` (superseded the earlier column-split `MultiplexedComputeBackend` + `ANEMatrixLane` prototype, which were removed in commit `f8e7f58` in favor of full fused multi-layer ANE prefill + Metal KV handoff and `ChannelSplitANEFFN`)

