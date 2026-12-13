---
kind: domain
status: verified
verified-on: macOS 27.2 (Metal 4 / metalfe-32023.922.4), offline metal-tt sweep across 29 iOS 27.0 & macOS 27.0 parts; live hardware runs on M2 Pro (g14s) and M3 (g15g)
---

# 0020 iOS, M4, M5, and M6 Apple GPU Subtypes & AGX3 Revisions (RevA–RevD)

Extends [0002](0002-architectures-and-instruction-sets.md), [0016](0016-agx3-arithmetic-bitwise-and-modifiers.md), [0017](0017-agx3-hmma-and-scoreboard-waits.md), and [0018](0018-agx3-simd-barriers-memory-and-rt.md) to all 24 macOS & iOS Apple Silicon GPU parts (`applegpu_g12p`..`applegpu_g19p`).

## 1. Empirical Claims

| # | Claim | Evidence | Status |
|---|---|---|---|
| 1 | Six previously unrecorded iOS phone subtypes compile under `-platform_version ios 27.0 27.0`: `g12p` (`0x0d2`), `g13p` (`0x122`), `g14p` (`0x172`), `g15p` (`0x262`), `g16p` (`0x1b3`), and `g18p` (`0x173`). | Offline `metal-tt` sweep of 29 candidate parts on iOS 27.0 & macOS 27.0. | OBSERVED |
| 2 | `applegpu_g15p` (A16, `0x262`) is **AGX2** (low nibble `2`), 100% byte-identical to M1/M2 (`g13g`..`g14d`) and A14–A15 (`g13p`, `g14p`), NOT AGX3. | Byte-exact `__TEXT,__text` SHA-256 (`6b84f57c` / `e1579fe1`) matching live M2 Pro (`g14s`) serialized `MTLBinaryArchive` slices. | HARDWARE-VERIFIED |
| 3 | All 24 Apple GPU parts collapse into **6 byte-identical machine-code classes**: `AGX2-Legacy` (`g12p`), `AGX2-Unified` (`g13p/g/s/d`, `g14p/g/s/d`, `g15p`), `AGX3-RevA` (`g15g`), `AGX3-RevB` (`g15s/d`, `g16p/g/s`, `g17p`), `AGX3-RevC` (`g17g/s/d`, `g18p`), and `AGX3-RevD` (`g18g/m`, `g19p`). | SHA-256 comparison across `al_vec_add` and `al_fma_simd` compiled via `metal-tt`. | OBSERVED |
| 4 | Base M3 (`g15g`, RevA) differs from M3 Pro/Max, M4, A17 Pro, and A18 (`g15s/d`, `g16p/g/s`, `g17p`, RevB) solely by two 8-byte scoreboard-wait sleds (`06 04 06 00×3` and `06 80 06 00×3`, `+16 B`). | Exact hex diff of `g15g` (`136 B`) vs `g16p`/`g16g` (`120 B`). | OBSERVED |
| 5 | **AGX3-RevC (`g17g/s/d` M5, `g18p` A19 Pro — `MTLGPUFamily.apple10`)** introduces compact 8 B device ld/st (`0f`/`2f`), 6 B memory wait (`41 00 80 00 00 00`), 6 B compact barriers (`27 51 00 06 00 00` TG / `0f 69 00 06 00 00` device), 10 B SIMD reduce (`2f/27 00 ... 27 80 {ac\|ad\|ab\|af}`), and 14 B `simdgroup_mma` (`2f 00 05 cb ...`). | Differential 17-kernel probe (`fadd`, `fmul`, `fsub`, `fimm`, `fma`, `fmin`, `fmax`, `xor`, `and`, `or`, `simd_*`, `barrier`, `mma`) on `applegpu_g17g`. | OBSERVED |
| 6 | **AGX3-RevD (`g18g` M6, `g19p` A20 — `MTLGPUFamily.apple11`)** introduces clean fixed-width 8 B FP32 ALU (`e5` add, `ed` mul, `a5` imm with identical 6-bit literal `0xb9 = 1.5`, `f5` fma), 4 B `c2 02 {21\|01} 04` min/max, 6 B SIMD reduce (`6b 01 ... 46/47 {a0\|b0\|c0\|d0}`), 2 B wait (`68 00`), `08 00` nop, and `08 04` stop, while preserving the 6 B compact barriers and 12 B MMA core from RevC. | Differential 17-kernel probe on `applegpu_g18g` and `applegpu_g19p`. | OBSERVED |
| 7 | `AGX3-RevD` `fadd32` (`0xe5`) and `fmul32` (`0xed`) differ by a single bit (bit 3 of byte 0) at identical 8-byte width, enabling equal-length machine-code patching analogous to RevA/RevB `0x1c ↔ 0x1d`. | Byte-for-byte diff of `k_fadd` vs `k_fmul` on `applegpu_g18g` (`114 B` vs `114 B`). | OBSERVED |
| 8 | Metal 4 inline `mpp::tensor_ops::matmul2d` compiles cleanly offline for `g15g` (`898 B`), `g16g` (`794 B`), `g17g` (`806 B`), and `g18g` (`806 B`). | `xcrun metal -std=metal4.0` + `metal-tt` sweep. | OBSERVED |

## 2. Implementation in `BasaltSilicon`

- `AGXISA.swift` / `AGX3RevCDDecoder.swift`: Added `AGXRevision`, the 6 iOS subtypes (`24` total in `AGXArchitecture.known`), and full RevC/RevD instruction encode/decode support.
- `AGX3Decoder.swift` / `AGXBinaryArchive.swift`: Revision-scoped disassembly and auditing (preventing `08 00`/`08 04` false positives on RevA/RevB slices).
- `AGXGenerationProfile.swift`: Added `.m6` profile and fixed `applegpu_g15p` to resolve to `.m2` (AGX2) rather than `.m3`.
