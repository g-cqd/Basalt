---
status: accepted
date: 2026-10-22
---

# 0002 — A capability is bound to the OS build that verified it

## Context

Most of what Basalt can use is not promised by any SDK: private classes in AppleNeuralEngine, a private
key on MPSGraph, IOReport, coprocessor instructions in reserved encoding space. Even the public parts
change behaviour between releases. Two observations on one day made the point:

- An fp32 identity program that the neural engine's compiler **rejected** on 26A5388g **compiles** on
  26B5112a. A test written to prove the error path had started proving the OS.
- MPSGraph's default fp16 routing kept an fp32 accumulator when its test was written, and on macOS 27.2
  (26B5112a) it rounds at fp16: backward error 2.7e-4 to 4.2e-4, against 1e-5.

Neither was visible from availability attributes or version numbers. Both were visible to a test.

## Decision

1. **Presence is probed at run time, never inferred from a version.** A framework by `dlopen`, a class
   by `objc_getClass`, a property by `class_getProperty`, a selector by its signature, a device by the
   IO registry, an instruction by a guarded trap, a CPU feature by `sysctl`. Absence is reported as an
   unavailable backend with the reason, never a crash.
2. **Behaviour is bound to the build that verified it.** What a capability does (what compiles, what
   precision it keeps, what it costs) is recorded with the OS build and the machine it was measured on,
   and the code relying on it names that build, as `ANEGraphConstraints.verifiedBuild` does. On any
   other build the difference is reported in the backend's provenance rather than assumed away.
3. **Tests that pin behaviour are scoped to the releases they measured.** A behaviour change is a
   known issue only on the releases where it was observed (`withKnownIssue … when:` an OS check), so an
   older system is still held to the old behaviour, and a fix on a newer one turns the test red.
4. **New capabilities enter the ledger below** with their probe, their gate and their build. A changed
   behaviour is a new row, and the old row stays.

## The ledger

Machine for every "verified" entry unless stated: Apple M2 Pro, 16 GiB.

| Capability | Probe | Gate in code | Verified on | Notes |
|---|---|---|---|---|
| Neural engine: in-memory MIL compile and evaluate | `basalt_ane_probe`: `dlopen` the framework, four `_ANE*` classes, `H11ANEIn` in the IO registry | `ANERuntime.availability`; `ANEGraphConstraints.verifiedBuild` = 26A5388g, mismatch reported by `ANERuntime.buildWarning` | 26A5388g (M1); 26B5112a: every ANE suite passes against the oracle | Constraints were established on 26A5388g; on 26B5112a they still hold for every lowered program in the suite |
| Neural engine: fp32 program edges | Compile of an fp32 identity | None: the engine emits fp16 edges only | Rejected on 26A5388g; **compiles** on 26B5112a | Numerics on 26B5112a unmeasured, so not used |
| MPSGraph `allowedComputeDevices` (private key) | `class_getProperty` on `MPSGraphCompilationDescriptor` before any write | `MPSGraphPlacement.isSupported`; `.unavailable` otherwise | 26B5112a: pinned-placement suites pass | |
| MPSGraph default fp16 routing keeps an fp32 accumulator | Backward error against the oracle | Production pins `.gpu`; test is a known issue from 27.2 | Held when written; **does not hold** on 26B5112a (2.7e-4 to 4.2e-4) | |
| AMX coprocessor | `AMX_SET`/`AMX_CLR` under a SIGILL handler, once | `camx_available()` | 26B5112a: AMX suites pass | The manifest states AMX is absent after M3; not probed here, no such part available |
| SME | `sysctl hw.optional.arm.FEAT_SME` | `SMEBackend.probe` | 26B5112a: 0, backend reports unavailable with the key | |
| BNNS fp16 matrix multiply | `BNNSMatMul` of 2×3 | `basalt_bnns_available()` | 26B5112a: Accelerate suites pass | Deprecated in the SDK; roadmap 0002 |
| BNNS mixed fp32 activations / fp16 weights, fp32 output | Identity preserves non-half-representable, large, tiny and odd values; 4095-term sum and mixed oracle shapes | `basalt_bnns_mixed_available()`; widened-weight fallback if false | M2 Pro, 26B5112a: mixed precision suite and exact-token SmolLM2-135M f16 comparison pass | Avoids whole-weight widening without narrowing activations; shared-load evidence in diary 2026-10-24-04 |
| Neural engine: `mapIOSurfacesWithRequest:cacheInference:error:` | `respondsToSelector:`, then a call on a compiled identity model | None: not adopted | 26B5112a: returns YES, mapped evaluate returns the right bytes | No measurable latency gain over six runs (ratio 0.78 to 1.18, loaded machine) |
| Neural engine: real-time task (`beginRealTimeTask`) | Decompiled gate in `aned` | None: not adoptable | 26B5112a: `_ANEXPCServiceHelper allowRestrictedAccessFor:` reads an entitlement | Refused without the restricted-access entitlement |
| Neural engine: direct `ANECCompile` capture | `Scripts/probes/ane-compile.m`, status and nonempty HWX | Standalone probe only; no backend adoption | 26B5112a (M2 Pro), 26B5101f (M1), 25G241 (M3) | Directory-prefix keys require trailing slashes; HWX reader/spec in domain/ane 0002–0003 |
| Neural engine: explicit precompiled HWX load | `Scripts/probes/ane-run-hwx.m` on the original add program | None: route unavailable in these runs | 26B5112a/26B5101f: code 57, underlying 23, stage 4; 25G241: code 6 / 0x170004 | No hardware evaluation reached; not evidence about edited-code acceptance through JIT |
| Neural engine: scalar-multiply rounding over the tested normal domain | `Scripts/probes/ane-scale-semantics.m`, 4096 outputs × six coefficients × three machines | Research capture/oracle only; no backend tolerance or host-oracle changes | 26B5112a (M2 Pro), 26B5101f (M1), 25G241 (M3): bit-exact nearest-away match for every captured output | Ties-to-even differs at 684 inputs for ±3, four for 1.1; not a universal ANE rounding claim (domain/ane 0004) |
| GPU: edited AGX2 literal, source modifiers and saturation | `Scripts/probes/agx-word-probe.swift`, fresh process per edit, archive-miss refusal and completed GPU evaluation | Research tooling only; no backend adoption | 26B5112a (M2 Pro), 26B5101f (M1): all 256 literals and 32 modifier/saturation combinations agree bit for bit | 576 evaluations / 2304 outputs; finite fadd32 domain only, domain/agx 0008 |
| GPU: typed assembly-authored arithmetic blocks | `Native/kernels/agx2`, checked splice plus `agx-word-probe.swift --kernel`, fresh process/archive-miss refusal | Research only; compiler I/O/metadata shell retained | 26B5112a (M2 Pro), 26B5101f (M1): two blocks, 16384 hand-assembled outputs match exactly | Not a full kernel generator, not AGX3/ANE support; domain/agx 0009 |
| GPU: complete typed AGX2 elementwise entry and guarded launch | `Native/kernels/agx2/complete`, xy_a_v1 static gates, fresh-process `--guarded` executions | Research-only fixed metadata envelope; not a runtime backend | 26B5112a (M2 Pro), 26B5101f (M1): 96 positive evaluations, 587998 exact outputs, intact guards | Two intentional raw store-to-x negatives complete then fail the live read-only check; domain/agx 0010 |
| GPU: resized pinned-envelope archives and precompiled interface library | `agxasm pack/library`, makeLibrary(URL:), archive-miss refusal and guarded executions | Research only; explicit g13g-26B5101f / g14s-26B5112a captures, same resource ABI | M1 26B5101f, M2 Pro 26B5112a: 136 evaluations, 869864 exact outputs, body sizes 40...496 | No caller-side source-compile/add-pipeline/serialize step; driver internals and general metadata semantics unresolved (domain/agx 0011) |
| GPU: explicit eight-word scratch-resource profile | xy_a_v3, checked resource-word edit 4 to 8, r3...r7 bilinear-residual variants | Research only; v1/v2 remain four-word profiles, r1/uniform protection unchanged | M1 26B5101f, M2 Pro 26B5112a: 76 evaluations, 291884 exact outputs | Field role inferred from controlled compiler captures; accepted bounded execution verified, arbitrary allocation semantics unknown (domain/agx 0012) |
| GPU: unary and four-word literal maps | xy_map_v1/xy_map4_v1, checked index scaling, mask15 raw-word I/O | Research-only pinned envelopes; old profiles unchanged | M1 26B5101f and M2 Pro 26B5112a: exact KernelRace outputs and guards | No y load in executable; scalar declaration still present in identity carrier; domain/agx0013 |
| IOReport energy and DRAM counters | `libIOReport` entry points | `CBasaltMeter` | Used by the traffic census | Private library, measurement only |
| Metal fp32 `precise::exp` and `precise::log` agree with libm | The delta-rule scalars against `GatedDeltaNet`, 128-term sums over up to 1,500 tokens | Tolerance 1e-5 in `MetalHybridKernelTests` and `MetalHybridBlockTests` (measured worst 4.8e-7) | 26B5112a (M2 Pro) | Not probed on another build; a looser device would fail the gate, not drift |
| A blit encoder ahead of a concurrent compute encoder, in a command buffer made with unretained references, orders a copy of the state before the kernels that rewrite it | A chained run stopped at every offset of a batch, final state against the unbatched run, bit for bit | `MetalHybridChainTests`, `MetalHybridCheckpointTests` | 26B5112a (M2 Pro) | Public API; the row records that the ordering was observed, not only documented |
| `@TaskLocal` values are not seen by code the Metal compiler runs on its own `Thread` | A fold toggled by task-local gave 403 and 403 launches; by a plain static, 403 and 404 | None: a plain static is read where the plan is made (`MetalKernel.q6KBlockFoldPays`) | 26B5112a, Swift 6.4.0 | Applies to any task-local read during `MetalGraphProgram.build`, including `q4KBlockFoldPays` and `replicatesNormalisation` |
| Neural engine: `_ANESharedEvents` hardware Metal↔ANE synchronization (`eventType = 0`, non-NULL completionHandler, distinct producer/consumer `MTLCommandQueue`) | `ANESharedEventAndMultiplexerTests`: GPU `cb1` -> ANE -> GPU `cb2` completes in firmware (~318 µs) | `ANESharedEventPair`, `CBasaltANE` (`basalt_ane_shared_event_pair_create`) | 26B131 (M3, `h15g`) | Recorded with evidence in `docs/domain/ane/0010` |
| Neural engine: full fused multi-layer MIL transformer stages (`constexpr_affine_dequantize` per-channel INT8 + FP16, grouped-conv RoPE, GQA causal attention + KV export, SwiGLU/GeGLU) under 176 MiB/stage | `ANEFullTransformerTests` & `BasaltServerAcceleratorTests` (Killer Combo `--ane-hybrid` and Pure ANE `--ane`) match `LanguageModel` / `llama.cpp` greedy tokens bit-for-bit | `ANEFullTransformerProgram`, `ANEFullTransformer` | 26B131 (M3, `h15g`) | 6,397 t/s pp / 229.8 t/s Metal decode on SmolLM2-135M f16; 2,031 t/s pp / 40.4 t/s Pure ANE on Qwen3-0.6B Q8_0 |
| Apple9+ (`applegpu_g15g`) GEMV full-occupancy & `h15g` ANE `sin(x=)`/`cos(x=)` MIL support | `MetalKernelOccupancyTests` and `MILOperationSurfaceTests` | `ANEGraphConstraints` | 26B131 (M3, `g15g` / `h15g`) | `sin`/`cos` compile and evaluate cleanly on `h15g` while remaining generation-dependent on older parts |
| Neural engine: precompiled HWX direct load, on-disk HWX cache & native NEON dense compiler (`h14g`/`h14s` and `h15g`) | `basalt_ane_hwx_precompiled_supported()` live probe + `ANENativeCompilerTests` + `_ANEClient.loadModel:options:qos:error:` with `kANEFModelPreCompiled` and `kANEFPerformanceStatsMask = 0x7f` | `ANENativeCompiler`, `ANEHWXCache`, `CBasaltANEHWX.c`, `ANEGraphBackend`, `ANECompiledGraph` | **Permitted** on 26B123 (M2 Pro, `h14s`) and 26B131 (M3, `h15g`); **refused** on 26C5035r (M1, `h13g`, code 57 / stage 4) so automatically bypassed on M1 | NEON emits 2048×2048 INT4 in 0.13 ms (6.03 TOPS on M3, 2.20 TOPS on M2 Pro); HWX disk cache cuts warm `SmolLM2-135M-f16` `ANEFullTransformerTests` from 16.07 s to 2.81 s (**5.7× faster**) and `Live multi-layer heterogeneous prefill` from 19.06 s to 1.96 s (**9.7× faster**) |
| Neural engine: native per-channel INT4 MIL (`constexpr_blockwise_shift_scale`) | `ANEFullTransformerProgram` + live M1/M2 Pro/M3 hardware verification (`maxErr = 0.0000`) | `MILEmitter.blockwiseInt4Constant`, `ANEFullTransformerProgram.Builder.isNativeInt4Quantisation` | 26C5035r (M1, `h13g` via `_ANEInMemoryModel`), 26B123 (M2 Pro, `h14s`), 26B131 (M3, `h15g`) | Halves weight footprint vs INT8 (4× vs FP16), doubles layers per 176 MiB stage, and speeds up SwiGLU FFN eval 1.39× over INT8 (`122.3 µs` vs `170.1 µs` on M3) |
| AMX extended ISA: BF16 `matfp` (mode 1) and `genlut` (op 22, modes 12/13) fused Q4 × INT8 -> INT32 | `camx_has_bf16()` (numerical `2.0 * 3.0 = 6.0` check) and `camx_has_genlut()` (nibble expansion check); `AMXExtendedShaderTests` | `camx_has_bf16()`, `camx_has_genlut()`, `CBasaltAMXExtended.c` | **GENLUT**: M1 (26C5035r), M2 Pro (26B123), M3 (26B131); **BF16**: M2 Pro (26B123), M3 (26B131) — absent on M1 (`matfp` mode 1 returns `769.066` instead of `6.0`) | Split probes ensure M1 uses GENLUT Q4×INT8 (2.9× faster on cold-DRAM decode) while safely gating BF16 `matfp` to M2/M3+ |

Additional research observations (not production-backend adoption):

| Capability | Probe | Gate in code | Verified on | Notes |
|---|---|---|---|---|
| GPU: looped dense AGX2 and two-output tiles | KernelRace integer oracle, guards and archive-miss refusal; dense_plan independent assembly and mask-alias regression | Pinned part/build envelopes; one-output 16x256 and two-output 8x256 launch validators | M2 Pro 26B5112a | Body sizes 150/174/250 bytes; explicit 8/12/20-word resources. Matched MSL controls pass; no performance claim (domain/agx 0014–0015) |
| Neural engine: mode-1 device open / direct preparation boundary | Local ANEServices probes and manually constructed evaluation object | None: no direct loader adopted | M2 Pro 26B5112a | Mode 1 opens; prepare returns 0x14, manual evaluation cancels with no output. Ordinary MIL compilation is not authored-HWX execution (domain/ane 0008 correction) |

## Consequences

- A capability discovered by reverse engineering (roadmap 0001) is not adopted on the strength of a
  symbol existing: it needs a probe that exercises it and a row here with the build that passed it.
- Moving to a new OS build means re-running the suites and adding rows, not editing old ones.
- `ANEGraphConstraints.verifiedBuild` stays 26A5388g until the constraints are re-derived on a new build
  by the same refusal probes that established them; passing suites show they still hold, not that they
  are still complete.
