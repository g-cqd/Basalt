---
kind: domain
status: reviewed
verified-on: macOS 27.2 (Xcode metal-tt offline compiler, applegpu_g17g and applegpu_g18g), differential float/float2/float4 load/store kernels
---

# 0022 AGX3 RevC (M5) and RevD (M6) Device Memory Encodings

Extends [0020](0020-ios-m4-m5-m6-agx3-revisions-and-fixed-8b-alu.md) with the empirically decoded device memory load and store instruction encodings for `AGX3-RevC` (`applegpu_g17g`, M5 / Apple10) and `AGX3-RevD` (`applegpu_g18g`, M6 / Apple11).

## 1. Empirical Claims

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | On `AGX3-RevC` (`applegpu_g17g`, M5), device memory loads and stores shrink from `14 B` (`RevA`/`RevB` `0x67`/`0xe7`) to an `8 B` fixed-width encoding: `b[0] in {0x0f, 0x2f}`, `b[1] = 0x00` (load) or `0x04` (store), `b[2] = 0x03`, and `b[3] = words << 1` (`0x02` = 1 word `float`, `0x04` = 2 words `float2`, `0x08` = 4 words `float4`). | Differential `metal-tt -arch applegpu_g17g` compilation of `ld1`/`ld2`/`ld4` kernels: `ld1 = 0f 00 03 02 18 22 10 c0`, `ld2 = 0f 00 03 04 38 2a 10 e0`, `ld4 = 0f 00 03 08 78 2a 10 80`, `st1 = 0f 04 03 02 01 06 10 c0`, `st4 = 0f 04 03 08 61 0e 10 80`. | OBSERVED |
| 2 | On `AGX3-RevD` (`applegpu_g18g`, M6), device memory loads and stores move to a `10 B` encoding: `b[0] = 0x29` (load) or `b[0] in {0xa9, 0x89}` (store), `b[1] = 0x01`, `b[2] = 0x00` (load) or `0x04` (store), and `b[3] = (words << 1) + 1` (`0x03` = 1 word, `0x05` = 2 words, `0x09` = 4 words). | Differential `metal-tt -arch applegpu_g18g` compilation of `ld1`/`ld2`/`ld4` kernels: `ld1 = 29 01 00 03 24 08 80 00 01 00`, `ld2 = 29 01 00 05 2c 08 80 50 01 00`, `ld4 = 29 01 00 09 04 08 80 70 01 00`, `st1 = a9 01 04 03 21 28 00 00 01 00`, `st4 = a9 01 04 09 01 28 00 70 01 00`. | OBSERVED |
| 3 | Across all three AGX3 device memory formats (`RevA/B` 14 B, `RevC` 8 B, `RevD` 10 B), vector load/store width (`1`, `2`, or `4` 32-bit words) is encoded directly in a single instruction byte, enabling exact round-trip decoding and re-encoding in `AGX3Instruction`. | Unit tests in `BasaltMetalTests` verifying byte-identical decode and re-encode of all hardware-captured `RevC` and `RevD` sequences. | REFERENCE-CHECKED |

## 2. Implementation in `BasaltSilicon`

- `AGXISA.swift`: Adds `deviceLoadRevC`, `deviceStoreRevC`, `deviceLoadRevD`, and `deviceStoreRevD` cases to `AGX3Instruction`.
- `AGX3RevCDDecoder.swift`: Decodes and round-trip re-encodes `RevC` (`8 B`) and `RevD` (`10 B`) device memory instructions.
