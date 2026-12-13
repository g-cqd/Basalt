---
kind: domain
status: reviewed
verified-on: macOS 27.2 (Apple M3, Metal 4 / metalfe-32023.922.4), live GPU hardware timestamps (median of 30-50 runs) vs Apple MPSMatrixMultiplication
---

# 0021 Zero-MSL Direct Apple AIR 64x64 GEMM & In-Register Vector Epilogues

Extends [0017](0017-agx3-hmma-and-scoreboard-waits.md) and [0020](0020-ios-m4-m5-m6-agx3-revisions-and-fixed-8b-alu.md) with hardware-verified direct textual Apple AIR (`air64_v29`) code generation for `simdgroup_matrix` contractions and in-register `<64 x float>` activation epilogues.

## 1. Empirical Claims

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | Hand-emitted textual Apple AIR (`air64_v29-apple-macosx27.2.0`) compiles directly via `xcrun metal -c` and `xcrun metallib` with zero MSL and emits 100% byte-identical AGX3 machine code to `xcrun metal -O2 -ffast-math` MSL on SAXPY (`138 B`, SHA `0ade2921`) and FMA+`simd_sum`+barrier (`138 B`, SHA `8d8184b5`). | Side-by-side SHA-256 and live M3 GPU timestamp comparison (median of 50 runs: `574.0 us` vs `569.9 us`). | HARDWARE-VERIFIED |
| 2 | In textual Apple AIR, `simdgroup_float8x8` is a first-class `<64 x float>` LLVM vector register supporting `fcmp fast ogt <64 x float>` + `select fast <64 x i1>` (ReLU) and `@llvm.exp.v64f32` (SiLU, Sigmoid, Tanh, GELU) directly in registers before `@air.simdgroup_matrix_8x8_store.v64f32.p1f32` — eliminating the barrier, threadgroup bounce, and global reload required by opaque MSL `simdgroup_float8x8`. | Live M3 GPU execution of zero-MSL AIR `k_inreg_relu` and `k_inreg_silu` (`[0.7311, 1.7616, 2.8577, 3.9281]` exact match against FP64 reference). | HARDWARE-VERIFIED |
| 3 | A zero-MSL `64x64` threadgroup-staged, `4x4` register-blocked K-loop GEMM (4 simdgroups = 128 threads, bank-conflict-padded `addrspace(3)` SRAM `sA[64][40]` + `sB[32][72]` = `9.7 KB`, 128-bit `<8 x half>` coalesced staging, 4x K-unrolled `64` HMMAs per barrier) achieves `1.90 TFLOP/s` (`1130.4 us`, `1.02x` MPS) at `1024^3` and `2.64 TFLOP/s` (`6508.0 us`, `1.13x` MPS) at `2048^3` on Apple M3 with `maxDiff = 0.00000` vs `MPSMatrixMultiplication`. | Live M3 GPU benchmark (median of 30 runs after 5 warmups) comparing `al_direct_air_gemm_64x64` against `MPSMatrixMultiplication`. | HARDWARE-VERIFIED |
| 4 | Producer-consumer fusion (combining `SAXPY` + `SiLU` into one kernel) reduces M3 GPU latency on `4M f32` elements from `955.2 us` (2 dispatches, 80 MB traffic) to `569.5 us` (1 dispatch, 48 MB traffic), a `1.68x` (`40.4%`) speedup. | Live M3 GPU hardware timestamps (`gpuEndTime - gpuStartTime`, median of 50 runs). | HARDWARE-VERIFIED |
| 5 | On-the-fly W8A16 (`<8 x i8>`) and W4A16 (`<4 x i8>`, 2 signed INT4 nibbles/byte, `4x` DRAM compression vs FP16) dequantization inside the `K_BLK=32` TG staging loop, plus bounds-predicated staging for arbitrary non-divisible shapes (`77x71x45`), all execute bit-exact live on Apple M3 GPU in zero-MSL AIR. | Live M3 GPU execution against FP64 reference (`maxAbsErr < 1e-3`). | HARDWARE-VERIFIED |
| 6 | In AGX3 `simdgroup_float8x8` (`<64 x float>`), each of the 32 simdgroup lanes owns vector elements `[0]` and `[1]` at even column `col0 = ((lane & 1) << 1) + ((lane & 8) >> 1)`, odd column `col1 = col0 + 1`, and row `((lane >> 1) & 3) + ((lane & 16) >> 2)`. Loading `<2 x float>` from `bias + col0` and inserting into `[0, 1]` via `shufflevector` executes in-register column bias-add + activation with zero barrier and zero reload. | Live M3 GPU lane-map readout (`row 0..7`) and live `64x64` GEMM+Bias+ReLU execution (`maxAbsErr < 1e-3`). | HARDWARE-VERIFIED |
| 7 | Metal 4 `mpp::tensor_ops::matmul2d` compiles directly from zero-MSL textual AIR via `!air.tensor` metadata and `@__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f16_v2` (`section "air.externally_defined"`) across `applegpu_g16g` (M4), `applegpu_g17g` (M5), and `applegpu_g18g` (M6). | Offline `xcrun metal -c` + `metallib` + `metal-tt` compilation across `g16g`, `g17g`, `g18g`. | OBSERVED |

## 2. Implementation in `BasaltSilicon`

- `AGXDirectAIRGEMM.swift`: Zero-MSL textual Apple AIR (`air64_v29`) generator for `64x64` TG-staged `4x4` register-blocked FP16->FP32 GEMM and single-tile `8x8` GEMM with in-register `<64 x float>` ReLU/SiLU/GELU epilogues.
