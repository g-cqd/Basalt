# Accelerators (Metal, ANE, AMX, BNNS & MPS)

Basalt targets all three Apple Silicon compute fabrics — **Metal GPU**, **Apple Neural Engine (ANE)**, and **CPU (AMX / BNNS)** — under one capability-probed architecture (ADR-0002). Every backend is verified against `ReferenceBackend`.

## 1. Compiled Metal GPU (`BasaltMetal`) — Primary Baseline

`MetalBackend` + `MetalGraphBackend` lowers whole transformer blocks (dense, Gated DeltaNet hybrid, and routed MoE) into single compiled Metal command regions with aggressive operator fusion and minimal synchronization barriers.

### Key Metal Kernels

| Shader file | Role | Highlights |
| --- | --- | --- |
| `Quantised.metal` | Decode GEMV | 4-row-per-simdgroup & super-block kernels for `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MLX4`, `MLX8`, plus fused RMSNorm + bias twins (up to **90.4 GB/s** on M3's 92.8 GB/s DRAM roof) and `metalSPARSE 2:4`. |
| `PackedGEMM.metal` | Quantized Prefill GEMM | Hardware `simdgroup_half8x8` MMA reading packed `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` weights directly with `BM=64, BN=64, BK=32, LD=40` staging and fused SwiGLU/GeGLU gated epilogues (**2.64–2.85 TFLOP/s** on M3). |
| `SkinnyGEMV.metal` | Multi-token Verification & Batched Decode | Hardware `simdgroup_matrix` MMA (`BM=8, BN=16`) for `M = 2..8` tokens (speculative verification, DFlash 2 blocks, `BatchedDecodeScheduler`). |
| `Tiled.metal` / `Dense.metal` | FP16 / FP32 GEMM & GEMV | Checked, unchecked, narrow-aligned, and gated-epilogue tiled GEMMs plus FP16 activation narrowing. |
| `Flash.metal` / `FlashDecode.metal` | Attention | Single-launch FlashAttention for prefill (including sliding-window masks and head dimensions up to 512) + split-K Flash-Decoding for long-context decode. |
| `AttentionKIVI.metal` | Quantized KV Attention | Native KIVI-4 and KIVI-2 append + split attention directly on GPU without widening to FP16. |
| `Hybrid.metal` / `HybridChunked.metal` | Gated DeltaNet | Causal depthwise Conv1d, per-head L2 norm, recurrent delta rule, and chunkwise WY prefill in FP32 recurrent state. |
| `GatherMM.metal` | Compiled MoE | `moe_route_topk`, `gather_mm_{f32,f16,q4_0,q8_0,q4_K,q5_K,q6_K}`, and `moe_combine` for Qwen 3.5/3.8 MoE and Gemma 4 MoE (`per_expert_scale`). |
| `Sampling.metal` / `MetalDecodeChain` | Chained GPU Decode | Batches up to 8 decode steps (`--decode-batch 8`) into one Metal submission with on-device argmax and row-gather, preventing Apple Silicon's 6–7 ms GPU idle DVFS frequency drop. |

## 2. Apple Neural Engine (`BasaltANE`)

`BasaltANE` compiles MIL programs directly via `AppleNeuralEngine.framework` (probed and bound via `Abysm` under ADR-0002) and executes through zero-copy `IOSurface` buffers.

### Execution Modes

| Mode | CLI Flag | Architecture | Best For |
| --- | --- | --- | --- |
| **The Killer Combo** | `--ane-hybrid` | **Full Fused ANE Prefill → Compiled Metal Decode.** `ANEFullTransformer` compiles entire multi-layer transformer stages into 1–3 fused ANE procedures (<176 MiB/stage) with **zero per-layer CPU round-trips** (RMSNorm, FP16 or per-channel INT8 `constexpr_affine_dequantize` Q/K/V/O convs, optional QK-norm, grouped-conv RoPE, GQA causal attention over static KV capacity `C` + additive mask livein, SwiGLU/GeGLU FFN, final RMSNorm). Auto-chunks prompts at `--ane-chunk` (default 256) and scatters rotated channel-major FP16 K/V directly into `MetalKeyValueCache` via `ChannelMajorFP16KeyValueSink`, then hands off to compiled Metal decode. | Keeping the GPU free during prompt prefill while getting full compiled Metal decode speed (**6,397 t/s** pp / **230–333 t/s** tg on M3). |
| **Pure ANE End-to-End** | `--ane` | Compiles both prefill stages (`S = chunk`) and `S = 1` decode stages on ANE. Runs **100% on ANE with 0% GPU utilization**. | Minimum power / battery life, or running inference while the GPU is saturated by rendering/video/training (**2,031–6,437 t/s** pp, **40–105 t/s** tg on M3). |
| **Splash Channel-Split FFN** | `--ane-split <0.1..0.9>` | `ChannelSplitANEFFN` splits each layer's FFN intermediate dimension across GPU and ANE concurrently, guarded by `ANEWatchdogHandoff` (fail-open ticket deadlines). | Experimental GPU + ANE FFN concurrency on dense prefill. |
| **Per-Layer ANE FFN** | `--ane-prefill` | Offloads whole-layer FFN blocks to ANE with greedy auto-chunking over `LanguageModel.prefillOffloads`. | Diagnostic / per-layer offload comparisons. |

### Native ARM64 NEON HWX Compiler, On-Disk HWX Cache & Native INT4 (`docs/domain/ane/0011`)

- **Direct Precompiled HWX Loading (Architecture-Gated):** Passing `kANEFModelPreCompiled` with `kANEFPerformanceStatsMask = 0x7f` and `kANEFModelLoadPerformanceStats = 1` unlocks direct HWX loading and mapped `doEvaluateDirectWithModel:` dispatch without calling `ANECCompile`. Gated at runtime by `basalt_ane_hwx_precompiled_supported()` (verified **supported** on M2 Pro `h14s` `26B123` and M3 `h15g` `26B131`; **refused** with `code 57 / stage 4` on M1 `h13g` `26C5035r`, where Basalt transparently falls back to `_ANEInMemoryModel`).
- **ARM64 NEON Dense Compiler (`CBasaltANEHWX.c` / `ANENativeCompiler`):** Emits complete `0xBEEFFACE` HWX executables for both M2 (`h14g`, 408 B task text) and M3 (`h15g`, 444 B task text) across **FP16**, **INT8**, and **INT4** weights with hardware-fused **ReLU / Sigmoid / Tanh / SiLU / custom 128 B LUT**. Compiles a `2048×2048` INT4 layer in **0.13 ms** (vs `60–98 ms` in MIL) and achieves **6.03 TOPS** on M3 (`2.20 TOPS` on M2 Pro), automatically accelerating single-projection / fused-activation graphs in `ANEGraphBackend.compile`.
- **On-Disk HWX Cache (`ANEHWXCache`):** Caches compiled multi-layer MIL programs under `~/Library/Caches/dev.basalt.ane-hwx-cache/` keyed by `(arch, OS build, SHA-256 of MIL + weights)`. Cuts warm `SmolLM2-135M-f16` `ANEFullTransformerTests` reload from **16.07 s → 2.81 s** (**5.7×**) and heterogeneous FFN prefill startup from **19.06 s → 1.96 s** (**9.7×**).
- **Native Per-Channel INT4 (`constexpr_blockwise_shift_scale`):** Verified across **M1 (`h13g`)**, **M2 Pro (`h14s`)**, and **M3 (`h15g`)**; halves weight footprint vs INT8 (4× vs FP16), doubles layers per 176 MiB ANE stage, and runs SwiGLU FFN **1.39× faster** than INT8 (`122.3 µs` vs `170.1 µs` on M3).
- **NEON 8×8 Boundary Transposes:** `basalt_ane_neon_f32_to_f16_transpose` / `f16_to_f32` replace scalar Swift loops at ANE CPU boundaries.

### Zero-Copy Hardware Synchronization (`ANESharedEventPair` & `BasaltSilicon`)

`CBasaltANE` + `ANESharedEventPair` (also exposed standalone in `BasaltSilicon.MetalANEEventBridge` + `SharedIOSurfaceBuffer`) bridges `IOSurfaceSharedEvent` to `MTLSharedEvent` via `-[MTLDevice newSharedEventWithMachPort:]` and attaches `_ANESharedEvents` directly to `_ANERequest`, ordering GPU → ANE → GPU pipelines in firmware (~318 µs round-trip on M3 `26B131`). See [`docs/domain/ane/0010`](domain/ane/0010-shared-events-and-heterogeneous-multiplexer.md).

## 3. Standalone Apple Silicon Accelerator SDK (`BasaltSilicon`)

For game engines, shader tools, and custom compute pipelines that need direct **AGX GPU**, **ANE**, and **AMX** access without linking LLM inference or tokenizers, `BasaltSilicon` ships as an independent SwiftPM library (`CBasaltANE`, `CBasaltAMX`, `Metal` only):

- **`SiliconCapabilities.probe()`:** Live-verifies GPU ISA (`agx2` on M1/M2 vs `agx3` on M3+), Metal raytracing vs hardware RT (`hasHardwareRaytracing`), ANE architecture & precompiled HWX support, and AMX FP16 / BF16 / GENLUT support.
- **`AGXBinaryArchive`, `AGX2Decoder` & `AGX3Instruction`:** Parses `MTLBinaryArchive` (`0xCBFEBABE`) and `metal-tt` (`0xFEEDFACF`) slices; disassembles and audits **AGX2** (161-descriptor table covering M1/M2) and **AGX3** (M3+ HMMA `0xcf`, hardware raytracing `0x5f`, SIMD reductions/shuffles, barriers, memory loads/stores, scoreboard waits) and performs checked equal-length AGX3 archive patching (`docs/domain/agx/0018`).
- **`ANEShader` + `MetalANEEventBridge` + `SharedIOSurfaceBuffer`:** Direct NEON dense compilation (`compileNativeDense`), multi-layer MIL compilation (`compileMIL`), precompiled HWX loading, zero-copy `MTLBuffer` aliasing over ANE `IOSurface`s, and non-blocking hardware-synchronized GPU ↔ ANE execution (e.g., `1.71 ms` `512×512` path-tracing denoiser or `1.31 ms` 65K-hit Neural Radiance Cache MLP on M2 Pro ANE at 0% GPU).
- **`AMXCompute`:** Standalone `packFP16`/`gemmFP16`, `packBF16`/`gemmBF16` (`camx_has_bf16()`, M2/M3+), and fused `genlut` mode 13 + `matint` Q4×INT8 (`camx_has_genlut()`, M1/M2/M3 — **2.90× faster** than FP16 AMX on cold-DRAM decode).

## 4. CPU & Other Optional Providers

- **`BasaltAccelerate` (BNNS):** Public-SDK Apple Accelerate CPU provider supporting FP32, FP16, and mixed FP32-activation / FP16-weight matrix multiplies without narrowing activations.
- **`BasaltAMX`:** Apple M1–M3 CPU matrix coprocessor microkernel in C (`CBasaltAMX`) with FP16, native BF16 `matfp` (mode 1, M2/M3+), bit-exact INT8 `matint`, fused `genlut` Q4×INT8 (M1/M2/M3), and `OzakiAMXBackend` (Ozaki-II RNS high-precision arithmetic). Split runtime probes (`camx_available`, `camx_has_bf16`, `camx_has_genlut`) gate each ISA feature safely across M1, M2 Pro (2× P-cluster AMX units, `2.91 TFLOP/s`), and M3.
- **`BasaltMPS` & `BasaltMPSGraph`:** `MPSMatrixMultiplication` (public SDK) and `MPSGraph` (opt-in target isolating the private `allowedComputeDevices` KVC key to pin GPU execution and preserve FP32 accumulation on macOS 27.2+).
- **`BasaltBackends` (`ReferenceBackend` & `SMEBackend`):** `ReferenceBackend` is the always-available exact fallback and test oracle. `SMEBackend` probes `sysctl hw.optional.arm.FEAT_SME` and reports unavailable cleanly where SME is absent or unimplemented.

## Runtime Capability Probing (ADR-0002)

Basalt never assumes a hardware or OS feature exists based on OS version alone. Every optional backend exposes `.probe(...)` returning `.available(backend)` or `.unavailable(reason:)`, and every verified OS behavior is recorded in [ADR-0002's capability ledger](adr/0002-a-capability-is-bound-to-the-os-build-that-verified-it.md).
