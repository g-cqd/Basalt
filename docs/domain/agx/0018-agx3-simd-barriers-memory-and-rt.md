---
status: reviewed
verified-on: Apple M1 (applegpu_g13g), Apple M2 Pro (applegpu_g14s, macOS 27.2 26B123), Apple M3 (applegpu_g15g, macOS 27.2.1 26B131)
---

# 0018 AGX2 vs AGX3: SIMD Reductions/Shuffles, Memory, Barriers, Hardware Raytracing (`0x5f`), and ANE-Assisted Raytracing on M2

## 1. Claims

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | M1 (`applegpu_g13g`) and M2 Pro (`applegpu_g14s`) generate 100% byte-identical AGX2 machine code across loads/stores, barriers, SIMD reductions/shuffles, counted loops, HMMA, and Metal raytracing (`3,640 B` SW BVH loop), while M3 (`applegpu_g15g`, AGX3) shrinks raytracing by 44% (`2,054 B`) via dedicated 14-byte hardware raytracing instructions (`0x5f 0x02 ...`). | Differential `metal-tt -platform_version macos 27.0 27.0` translation of 10 minimal MSL kernels across `g13g`, `g14s`, and `g15g`. | **OBSERVED** |
| 2 | AGX3 8-byte SIMD reductions (`simd_sum`, `simd_product`, `simd_min`, `simd_max`) use `[b0, b1, r2, r3, r4, r5, b6, 0x12]` where `(b0, b1, b6)` = `(0x3f, 0x06, 0x14)` sum, `(0xbf, 0x06, 0x14)` product, `(0xbf, 0x05, 0x08)` min, `(0xbf, 0x07, 0x08)` max. | Fresh-process M3 `MTLBinaryArchive` patching with `.failOnBinaryArchiveMiss`: patching `simd_sum` on `1..32` changed output `528 → 32` (`max`) and `528 → 1` (`min`). | **HARDWARE-VERIFIED** |
| 3 | AGX3 10-byte lane exchanges (`simd_shuffle_xor`, `quad_shuffle_xor`, `simd_broadcast`) use `[b0, b1, r2, r3, r4, r5, lane<<1, 0x2c, 0x04, 0x00]` where `(b0, b1)` = `(0xc7, 0x04)` simd_xor, `(0xc7, 0x00)` quad_xor, `(0x47, 0x04)` broadcast. | Fresh-process M3 `MTLBinaryArchive` patching with `.failOnBinaryArchiveMiss`: patching `xor(1)` on `1..32` changed `[2,1,4,3,...]` to `[5,6,7,8,1,2,3,4]` (`xor(4)`) and `[8,8,8,8,...]` (`broadcast(7)`). | **HARDWARE-VERIFIED** |
| 4 | AGX3 `threadgroup_barrier` is 6 bytes: `07 04 54 61 09 00` (`mem_threadgroup`) and `07 04 54 85 08 00` (`mem_device`); `mem_device_and_threadgroup` emits both sequentially. | Differential `metal-tt` capture across 5 barrier modes on `applegpu_g15g`. | **OBSERVED** |
| 5 | AGX3 device memory loads (`0x67 ... <words> 20 ...`) and stores (`0xe7 ... <words> 21 ...`) are 14 bytes for `words ∈ {1, 2, 4}` (`f32`, `f16x4`, `f32x4`). | Differential `metal-tt` capture of `load_store_{f32,f16x4,f32x4}` on `applegpu_g15g`. | **OBSERVED** |
| 6 | On identical 32,768-triangle / 1.05M primary-ray scenes (`870,212` hits), M3 HW RT runs 2.5× faster than M2 Pro SW BVH (`1.10 ms` / `955.2 Mrays/s` vs `2.74 ms` / `382.4 Mrays/s`). | Live median-of-11 Metal raytracing benchmark on M3 (`26B131`) and M2 Pro (`26B123`). | **HARDWARE-VERIFIED** |
| 7 | On M2 Pro (`h14s`), ANE wide-BVH ray-AABB slab broadphase (`4.35 ms` for 65K rays, `15.1 Mrays/s`) is 25× slower than GPU SW BVH, whereas fused ANE Neural Radiance Cache MLPs (`1.31 ms` / 65K hits, `49.9 M hits/s`) and 3-layer 3×3 conv path-tracing denoisers (`1.71 ms` at `512×512`, `4.58 TFLOP/s`) run asynchronously at 0% GPU cost. | Live `h14s` ANE benchmarks on `mbp23.local` (`26B123`) using direct mapped IOSurfaces (`doEvaluateDirectWithModel:`). | **HARDWARE-VERIFIED** |

## 2. Cross-Generation Translation Sizes (`g13g` vs `g14s` vs `g15g`)

| Kernel | M1 (`g13g`, AGX2) | M2 Pro (`g14s`, AGX2) | M3 (`g15g`, AGX3) | `g13 == g14` |
|---|---:|---:|---:|:---:|
| `load_store_f32` / `f32x4` / `f16x4` | 88 B | 88 B | 116 B | **Yes** |
| `tg_barrier_copy` | 128 B | 128 B | 180 B | **Yes** |
| `simd_sum` / `simd_shuffle_xor` | 94 B | 94 B | 124 / 126 B | **Yes** |
| `counted_loop` | 168 B | 168 B | 206 B | **Yes** |
| `hmma_f16_f32` | 218 B | 218 B | 264 B | **Yes** |
| `ray_intersect_tri` / `ray_intersect_any` | 3,640 / 3,688 B | 3,640 / 3,688 B | **2,054 / 2,064 B** | **Yes** |

## 3. ANE-Assisted Raytracing Measurements on M2 Pro (`h14s`, `26B123`)

| ANE Workload on M2 Pro (`h14s`) | Measured Time | Effective Rate | Recommendation |
|---|---:|---:|---|
| 64-way Wide-BVH Ray-AABB Broadphase (`65K rays × 64 AABBs`, FP16) | `4.35 ms` | `964 M ray-box/s` (`15.1 Mrays/s`) | Do **not** offload BVH to ANE (25× slower than GPU SW BVH, FP16 cracks) |
| **Fused 4-layer Neural Radiance Cache MLP** (`65,536` hits, `64→64→64→64→4` ReLU) | **`1.31 ms`** | **`49.9 M hits/s`** (`1.25 TFLOP/s`) | **Strong Yes** — replaces multi-bounce SW BVH via `MTLSharedEvent` at 0% GPU |
| **Fused 3-layer 3×3 Conv Path-Tracing Denoiser** (`512×512`, `16→32→32→4` ReLU) | **`1.71 ms`** | **`584 FPS`** (`4.58 TFLOP/s`) | **Strong Yes** — cuts spp 4×–8× concurrently with GPU rays via `MTLSharedEvent` |

Implemented in `Native/crates/agx/src/isa/agx3.rs`, `Native/crates/agx/tests/agx3_instructions.rs`, and `Sources/BasaltSilicon/{AGX2Table.swift, AGX2Decoder.swift, AGXISA.swift, AGXBinaryArchive.swift, ANEShader.swift, MetalANEBridge.swift}`.
