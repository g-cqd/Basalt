---
status: reviewed
verified-on: Apple M1 (h13g, macOS 27.3 26C5035r), Apple M2 Pro (h14s, macOS 27.2 26B123), Apple M3 (h15g, macOS 27.2.1 26B131)
---

# 0011 Direct Precompiled HWX Loading, Native NEON Compiler (h14g & h15g), and AMX Extended ISA

## 1. Claims

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | Passing `kANEFModelType = kANEFModelPreCompiled` together with `kANEFPerformanceStatsMask = 0x7f` and `kANEFModelLoadPerformanceStats = 1` loads synthesized `0xBEEFFACE` HWX binaries directly via `_ANEClient` with `doEvaluateDirectWithModel:` on M2 Pro (`h14s`, `26B123`) and M3 (`h15g`, `26B131`), without invoking `ANECCompile`. | Live hardware runs of `ANENativeCompilerTests` on M3 (`26B131`) and `test_m2_neon_hw` on M2 Pro (`26B123`): FP16, INT8, INT4, ReLU, Sigmoid, Tanh, and SiLU all returned `direct=1` and matched the FP32 oracle (`maxErr = 0.0000` linear/ReLU, `<= 0.0075` LUT). | **HARDWARE-VERIFIED** |
| 2 | On Apple M1 (`h13g`, macOS 27.3 `26C5035r`), `aned` still refuses precompiled HWX loading with `code 57 / stage 4`, so `basalt_ane_hwx_precompiled_supported()` must gate precompiled loading and fall back to `_ANEInMemoryModel`. | Live probe on `mbp20.local` (M1 `h13g`, `26C5035r`): `kANEFModelPreCompiled` + `mask 0x7f` returned `code 57 / stage 4`, while `_ANEInMemoryModel` compiled and evaluated INT4 cleanly (`direct=1`, `maxErr = 0.0000`). | **HARDWARE-VERIFIED** |
| 3 | The 16-bank `__KERN_0` weight layout (FP16, INT8, INT4) and all 128-byte activation LUTs (`Sigmoid`, `Tanh`, `SiLU`) are byte-identical between `h14g` (M2) and `h15g` (M3); only 11 header/descriptor words and `__TEXT,__text` length (`408 B` / reloc `0x178` vs `444 B` / reloc `0x18c`) differ. | Byte-for-byte diff of `ANECCompile` captures on M2 Pro (`h14g`) vs M3 (`h15g`), plus live execution of `CBasaltANEHWX.c` output on both machines. | **HARDWARE-VERIFIED** |
| 4 | Multi-pass bank chunking follows `pass_rows = 16 << cap` (`512` for `S <= 64`, `256` for `S = 128`), with per-channel INT4 adding a 64-byte two's-complement nibble LUT (`[0..7, -8..-1]`) at bank start and `word[0x15c] = 0x45`. | Byte-exact `__KERN_0` match against `ANECCompile` on `1024×1024 S=128` (`529,408 B`) and live M2 Pro / M3 execution up to `2048×2048 S=128` (`6.03 TOPS` on M3, `2.20 TOPS` on M2 Pro, `maxErr = 0.0000`). | **HARDWARE-VERIFIED** |
| 5 | Native per-channel INT4 MIL (`constexpr_blockwise_shift_scale`) compiles and executes across M1 (`h13g`), M2 Pro (`h14s`), and M3 (`h15g`), cutting weight footprint 2× vs INT8 (4× vs FP16) and speeding up SwiGLU FFN eval 1.39× over INT8 (`122.3 µs` vs `170.1 µs` on M3). | Live hardware execution on M1 (`26C5035r`), M2 Pro (`26B123`), and M3 (`26B131`). | **HARDWARE-VERIFIED** |
| 6 | On-disk HWX caching (`ANEHWXCache`) gated by `basalt_ane_hwx_precompiled_supported()` speeds up warm `SmolLM2-135M-f16` `ANEFullTransformerTests` 5.7× (`16.07 s → 2.81 s`) and multi-layer heterogeneous prefill tests 9.7× (`19.06 s → 1.96 s`) on M3. | Paired cold vs warm runs of `swift test -c release --filter ANEFullTransformerTests` and `BasaltANETests` on M3 (`26B131`). | **HARDWARE-VERIFIED** |
| 7 | AMX `genlut` (op 22, modes 12 & 13) is present on M1, M2 Pro, and M3 (`camx_has_genlut()`), whereas AMX BF16 `matfp` (mode 1, `1 << 42`) is present on M2 Pro and M3 (`6.0`) and absent on M1 (returns `769.066` without trapping, gated by `camx_has_bf16()`). | Live guarded probes on M1 (`26C5035r`), M2 Pro (`26B123`), and M3 (`26B131`); `AMXExtendedShaderTests` bit-exact over 4,995 Q4×INT8 outputs; cold-DRAM `M=16, N=4096, K=4096` decode runs 2.90× faster than FP16 AMX (`0.892 ms` vs `2.583 ms`). | **HARDWARE-VERIFIED** |
| 8 | M2 Pro exposes two independent P-cluster AMX units (`2.91 TFLOP/s` aggregate across 2 P-core threads vs `1.56 TFLOP/s` on 1 thread), while base M3 exposes one P-cluster AMX unit. | Multi-thread QoS-pinned AMX scaling benchmark on M2 Pro (`26B123`) and M3 (`26B131`). | **HARDWARE-VERIFIED** |

## 2. Cross-Generation HWX ABI (`h14g` vs `h15g`)

| Field / Offset | Apple M2 (`h14g` / `h14s`) | Apple M3 (`h15g`) |
|---|---|---|
| Mach-O `cpusubtype` (`0x008`) | `5` | `6` |
| `__TEXT,__text` length (`0x208`) | `408` bytes (`0x198`) | `444` bytes (`0x1bc`) |
| `__TEXT,__text` relocation offset | `0x178` (`78 01 00 00 05 00 00 07`) | `0x18c` (`8c 01 00 00 05 00 00 07`) |
| Header VA triple (`const`/`data`/`kern`) | `0x3a8` / `0x3b8` / `0x3c8` | `0x3b8` / `0x3c8` / `0x3d8` |
| Header metadata `0xb7c` / `0xbb8` / `0xbc0` | `0x66` / `0x11` / `0x03` | `0x6f` / `0x10` / `0x05` |
| Task stride words (`in` / `out`) | `+0x12c` / `+0x16c` | `+0x128` / `+0x168` |
| Tile control word `+0x118` (`S<=64` / `S=128`) | `0x200005` / `0x200001` | `0x200004` / `0x200000` |
| Precision word `+0x158` (FP16 / Quant) | `0x80020341` / `0x00008340` | `0x80021241` / `0x00009240` |
| Precision word `+0x15c` (FP16 / INT8 / INT4) | `0x00101c00 \| (act<<16)` / `0x81` / `0x45` | identical |
| Activation word `+0x160` (FP16 / Quant) | `0x00003c00` / `0x00104000 \| (act<<16)` | identical |

## 3. Measured Live Hardware Performance (NEON Native Compiler, `2048×2048`, `S = 128`)

| Machine | Kernel | NEON Compile | Driver Load | Direct Eval | Throughput | Max Error vs FP32 |
|---|---|---:|---:|---:|---:|---:|
| M3 (`h15g`, `26B131`) | FP16 `2048×2048` | `1.02 ms` | `14.00 ms` | `266.3 µs` | **4.03 TOPS** | `0.0000` |
| M3 (`h15g`, `26B131`) | INT8 `2048×2048` | `0.17 ms` | `6.89 ms` | `186.3 µs` | **5.76 TOPS** | `0.0000` |
| M3 (`h15g`, `26B131`) | INT4 `2048×2048` | **`0.13 ms`** | `4.12 ms` | **`178.0 µs`** | **6.03 TOPS** | `0.0000` |
| M3 (`h15g`, `26B131`) | INT4+SiLU `2048×2048` | **`0.12 ms`** | `4.56 ms` | **`186.9 µs`** | **5.74 TOPS** | `0.0075` |
| M2 Pro (`h14s`, `26B123`) | FP16 `2048×2048` | `0.85 ms` | `10.71 ms` | `516.1 µs` | **2.08 TOPS** | `0.0000` |
| M2 Pro (`h14s`, `26B123`) | INT8 `2048×2048` | `0.17 ms` | `6.74 ms` | `468.7 µs` | **2.29 TOPS** | `0.0000` |
| M2 Pro (`h14s`, `26B123`) | INT4 `2048×2048` | **`0.15 ms`** | `5.56 ms` | `488.5 µs` | **2.20 TOPS** | `0.0000` |
| M2 Pro (`h14s`, `26B123`) | INT4+SiLU `2048×2048` | **`0.16 ms`** | `5.42 ms` | `488.5 µs` | **2.20 TOPS** | `0.0075` |

Implemented in `Sources/CBasaltANE/{CBasaltANEHWX.c, ANETemplates.h, CBasaltANE.m}`, `Sources/BasaltANE/Runtime/{ANENativeCompiler.swift, ANEHWXCache.swift}`, `Sources/CBasaltAMX/CBasaltAMXExtended.c`, and `Sources/BasaltSilicon/`.
