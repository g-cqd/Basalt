---
status: reviewed
verified-on: Apple M2 Pro (applegpu_g14s / h14s, macOS 27.2 26B123), Apple M3 (applegpu_g15g / h15g, macOS 27.2.1 26B131)
---

# 0019 Cross-Generation AGX (M1–M5) & ANE Synthesis: `applegpu`, `AGXForge`, `coyote`, and `mlx-metal-kernels`

Synthesis of external Apple Silicon GPU/ANE research against Basalt's verified hardware capabilities on
M1 (`g13g` / `h13g`), M2 Pro (`g14s` / `h14s`), and M3 (`g15g` / `h15g`).

## 1. AGX ISA Knowledge Across M1, M2, and M3 (and M5 G17)

| Generation | GPU Slice | ISA | Key Verified Facts | Sources |
|---|---|---|---|---|
| **M1** | `g13g`/`g13s`/`g13d` | **AGX2** | 161-form 2–12 B ISA; 28 named `SR_*` special registers (`get_sr`, `SR = bits[21:16] | bits[27:26]<<6`); 2 scoreboard wait groups (`device_load` bit 30, `wait i` bit 8); 8-bit FP8 literal (sign + 3-bit exp bias 7 + 4-bit mantissa); 8×8 `simd_matrix_fmadd16/32` (`0x6f`, 8 B). | `dougallj/applegpu` (`28dd804`), Basalt `AGX2Decoder` & `AGX2Operands` |
| **M2** | `g14g`/`g14s`/`g14d` | **AGX2** | 100% byte-identical machine code to M1 across ALU, memory, barriers, SIMD shuffles, HMMA, and SW BVH raytracing (`docs/domain/agx/0018`). | Basalt M1/M2 differential probes + `applegpu` |
| **M3** | `g15g`/`g15s`/`g15d` | **AGX3** | New 2–16 B ISA: Dynamic Caching, 144 `GPR32` / 288 `GPR16` / 15 writable `FLAG0..14` + `FLAGTRUE/FALSE` (explicit predicate operands, no hidden exec stack), 6-bit unsigned float immediate (`docs/domain/agx/0007`), 8 B SIMD reductions, 10 B shuffles, 6 B barriers, 12 B `0xcf` HMMA, 14 B HW raytracing (`0x5f`). | Basalt `AGXISA`/`agx3.rs` + Apple `GPUCompiler.framework` `libLLVM.dylib` oracle |
| **M5** | `g17g`/`g17s`/`g17p` | **AGX3+NAX** | Adds 16×16 Neural Accelerator tensor MMA (`mpp::tensor_ops::matmul2d`, `op5106`): D-to-B register feed row-rotates lane 0 slot 4 from D(1,0) to B(8,0). | `sbryngelson/AGXForge` |

### Live Apple `libLLVM.dylib` Oracle Verified on macOS 27.2 / 27.2.1

AGXForge demonstrated that `/System/Library/PrivateFrameworks/GPUCompiler.framework/Versions/32023/Libraries/libLLVM.dylib`
ships intact `LLVMInitializeAGX2Disassembler` and `LLVMInitializeAGX3Disassembler` tables — only
`llvm::Target` slot `+0x88` (`MCInstPrinterCtorFn`) is null. Supplying a 10-line recording printer
vtable (slot 4 = `printInst`) decodes both **AGX2** (`agx2-apple-macos`, `g14s`) and **AGX3**
(`agx3-apple-macos`, `g15g`) live on both our M2 Pro (`26B123`) and M3 (`26B131`):

- `agx2`: `2a 81 c0 82 03 00` (`fadd32 rD, rS.discard, 1.5`) → `sz=6 opcode=1095 nops=5`
- `agx3`: `07 04 54 61 09 00` (`threadgroup_barrier(mem_threadgroup)`) → `sz=6 opcode=466 nops=3`
- `agx3`: `3f 06 00 00 00 00 14 12` (`simd_sum`) → `sz=8 opcode=16998 nops=5`
- Register metadata table on macOS 27.2.1 (`26B131`): **17,905 opcodes**, **500+ register classes**
  (`GPR16` 288, `GPR32` 144, `FLAGR` 17, `FLAGwritable` 15), with intact register & class names.

## 2. Head-to-Head Hardware Measurements on Apple M3 (`h15g` / `g15g`, macOS 27.2.1)

| Workload | Coyote (`coyote` + `mil_spec`, ANE) | Basalt Native NEON HWX (`ANEShader`, ANE) | Basalt Fused MIL (`ANEShader`, ANE direct) | Basalt Metal (`MetalBackend`, AGX3) |
|---|---:|---:|---:|---:|
| **Dense 2048×2048** compile+load | 184.1 ms (ANEC) | **5.4–13.6 ms** (**14–34× faster**, 0 ANEC) | — | 0 ms (precompiled metallib) |
| **Dense 2048×2048** eval p50 (FP16) | 870 µs (min 744 µs, S=1, 2 nodes) | **251.5 µs** (S=16) / **274 µs** (S=64, 1.96 TFLOP/s) | — | 322 µs (S=1) / 1001 µs (S=16) |
| **Dense 2048×2048** eval p50 (INT8 / INT4+SiLU) | Not supported | **175 µs** (INT8, 3.1 TFLOP/s) / **86 µs** (INT4+SiLU, **6.2 TFLOP/s**) | — | — |
| **SwiGLU FFN 256→1024→256** | 540 µs (min 367 µs, 2 nodes) | — | **93.8 µs** (min 81.1 µs, S=1, **5.8× faster**) / **84.5 µs** (S=16) | — |
| **Qwen3-0.6B MLP 1024→3072→1024** | 1,284 µs (min 1,077 µs, 2 nodes) | — | **423.4 µs** (min 378.6 µs, S=1, **3.0× faster**) / **454.8 µs** (S=16) | — |

## 3. Architectural Lessons Adopted & Actionable Roadmap

1. **From `dougallj/applegpu`**: Integrated `AGX2SpecialRegister` (28 SRs), `AGX2MemoryFormat`,
   `AGX2FloatImmediate`, and `AGX2Decoder.operandDetail` into `BasaltSilicon` (zero-dependency Swift SDK).
2. **From `AGXForge`**:
   - Single-command-buffer fused decode graph (7 dispatches/layer vs 16 in `mlx-lm`): `qmv_twin.metal`
     (position-chain Q4 dequant + fused residual/SwiGLU epilogue) and `attn_twin.metal` (in-kernel
     RoPE + KV append + 32-simdgroup split-K attention + butterfly merge) delivered **1.32× over `mlx-lm`**
     on Apple's own Metal compiler — confirming that **dispatch count + split-K attention + fused epilogues**,
     not hand-assembled ISA, drive the Metal speedup.
   - Apple's own `libLLVM.dylib` `MCDisassembler` oracle works on both AGX2 and AGX3 across macOS 27.2/27.2.1.
3. **From `coyote` / `mil_spec`**:
   - `e5rt` chained multi-shard streaming (`e5rt_stream_encode_program_operation` with ping-pong hidden
     buffers and in-place `state<>` KV ports) eliminates host round-trips between multi-shard ANE stages —
     valuable to adopt in `BasaltANE`'s `ANEFullTransformer` when models exceed single-program SRAM.
   - `coyote-apple`'s `CYO_HALF` / `CYO_PKT` per-kernel GPU timestamp profiling & parity-gated probe discipline.
4. **From `mlx-metal-kernels`**:
   - Confirmed our existing `BasaltMetal` kernels (`FlashDecode.metal`, `Quantised.metal` `gemv2_*`,
     `PackedGEMM.metal`, `AttentionKIVI.metal`) are already ahead of `mlx-metal-kernels` (whose
     `q4_gate_up_matvec_tiled` uses scalar `threadgroup` tree reductions rather than `simd_sum`, and
     whose `fused_qkv_rope_decode.metal` is still a 5-line placeholder with no Apple Silicon measurements).

## 4. Claims & Verdicts

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | Apple `GPUCompiler.framework` `libLLVM.dylib` decodes AGX2 (`g14s`) and AGX3 (`g15g`) machine words live on macOS 27.2 / 27.2.1 when `MCInstPrinterCtorFn` (slot 17) is supplied. | `Native/tools/verify-agx-oracle.sh`: `agx2` 17,905 opcodes / `agx3` 18,452 opcodes; 17,692/17,692 `words.tsv` corpus matches (`0` failures). | **HARDWARE-VERIFIED** |
| 2 | Basalt Native NEON HWX beats Coyote `mil_spec` by 14–34× on 2048×2048 compile+load and 3–6× on ANE FP16/SwiGLU/MLP eval latency on M3 (`h15g`). | Paired live M3 (`h15g`) hardware runs comparing Basalt `ANEShader` vs Coyote `coyote` + `mil_spec` (section 2 table). | **HARDWARE-VERIFIED** |
| 3 | Fusing Q RoPE + K RoPE + KV append + online-softmax split-K decode attention into one Metal dispatch (`attention_fused_decode_{f16,f32}`) cuts 2 launches and 1 barrier per layer and improves M3 decode tok/s across SmolLM2, Qwen3, Gemma 4, and Qwen 3.5. | `MetalDispatchCensusTests` (331/211 → 271/181 steps/groups across 30 layers) and live M3 release `basalt --serve` measurements (+7.9% to +28.3% decode tok/s). | **HARDWARE-VERIFIED** |
| 4 | Espresso `e5rt_execution_stream` chains multi-stage MIL graphs with ping-pong hidden buffers and resident `state<>` KV buffers updated via `slice_update` in one host submit per token. | `ANEE5ChainedPipelineTests` (synthetic 2-stage ping-pong state persistence + live `SmolLM2-135M` `ANEFullTransformer` e5rt decode on M3). | **HARDWARE-VERIFIED** |
| 5 | M5 (`g17g`) NAX 16×16 `matmul2d` D-to-B register feed row-rotates lane 0 slot 4 from D(1,0) to B(8,0). | External report from `sbryngelson/AGXForge`; not yet measured directly on M5 hardware in Basalt. | **INFERRED** |
| 6 | Folding Q RoPE + K RoPE + KV append into Flash-Decoding stage 1 (`attention_fused_decode_split_{f16,f32}`) cuts long-context split-K decode from 4 to 2 launches per layer with numerically equivalent output on float16 caches. | `MetalFusedSplitKDecodeTests` on M3: 2 vs 4 compiled steps; fused vs unfused `< 1e-3` over 18 steps (GQA 4/2, `hd = 64`, sliding window 12, ring wrap). End-to-end tok/s not measured. | **HARDWARE-VERIFIED** |
| 7 | A 64×64 analytic sphere tracer (16 lockstep steps + normals + Lambert shading) runs entirely on the ANE in one `e5rt` submission. | `ANERaytracerTests` on M3 (`h15g`): depth within 0.12 of an exact CPU ray-sphere oracle on interior hits; 289 µs/frame. | **HARDWARE-VERIFIED** |
| 8 | A Metal primary/shadow raytracer feeding a zero-copy, event-synchronised ANE radiance-cache MLP and an ANE 3×3 denoiser renders 128×128 frames in about 5–6 ms with no CPU copy between GPU and NRC. | `ANERaytracerTests` on M3: 5.0–5.8 ms/frame across eight runs; denoised variance strictly below the 1-spp input. | **HARDWARE-VERIFIED** |
| 9 | Untracked async ANE submissions, reused shared-event values, and unpinned `bytesNoCopy` IOSurface aliases can panic the kernel in `IOGPUFamily` on teardown. | One kernel data abort (`far: 0x10`, `IOGPUFamily`) during parallel interop tests; not reproduced on purpose. Diary 2026-12-06-01 §4. | **INFERRED** |

