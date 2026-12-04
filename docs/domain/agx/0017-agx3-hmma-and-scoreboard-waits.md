---
status: reviewed
verified-on: Apple M3 (applegpu_g15g, Metal toolchain 32023, macOS 27.2.1 26B131)
---

# 0017 AGX3 12-Byte HMMA (`0xcf`), `fma32`, and Scoreboard Waits

Recovered directly from Apple M3 (`applegpu_g15g`) `MTLBinaryArchive` slices via differential compilation (`mma_h2f_1` vs `mma_h2f_2`, `mma_h2h_1`, `mma_f2f_1`, `fma_1`) and verified by live fresh-process archive patching with `MTLPipelineOption.failOnBinaryArchiveMiss`.

## Claims

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | AGX3 `simdgroup_multiply_accumulate` (8×8 tile) is a 12-byte instruction with `b0 = 0xcf` and `b2 & 0xfc == 0x54` | Diffing `mma_h2f_1` (278 B) vs `mma_h2f_2` (290 B) isolates 12 B (`cf 02 54 02 00 08 0a 01 ca 43 24 01`); patching it to `6 × 06 00` in a fresh process with `.failOnBinaryArchiveMiss` changes output `16.0 → 8.0` | HARDWARE-VERIFIED |
| 2 | HMMA precision classes distinguish `(b1, b5 & 0x0c, b11)`: `(0x02, 0x08, 0x01)` = FP16×FP16→FP32, `(0x00, 0x08, 0x00)` = FP16×FP16→FP16, `(0x02, 0x04, 0x01)` = FP32×FP32→FP32 | Differential archives `mma_h2f_1`, `mma_h2h_1`, `mma_f2f_1` on `applegpu_g15g`; round-trip tested in `Native/crates/agx/tests/agx3_instructions.rs` | HARDWARE-VERIFIED |
| 3 | AGX3 32-bit fused multiply-add `fma32` is an 8-byte `0x09` form with `b2 = 0x1e` and `b7 = 0xc0` | Minimal `fma_1` archive (`09 01 1e 05 81 08 02 c0`), decoded and round-tripped in `agx::isa::agx3::Instruction::Fma32` | OBSERVED |
| 4 | `0x06 0x00` is a 2-byte hardware no-op/wait0 and `0x06 0x80` is a 2-byte memory scoreboard barrier | Substituting `6 × 06 00` for the 12-byte HMMA executes cleanly on M3 (`16.0 → 8.0`); `0x06 0x80` precedes ALU/HMMA consumers after `0x67` loads | HARDWARE-VERIFIED |

## Decoded Encodings

```
HMMA #1 (H×H+F→F): cf 02 56 02 01 88 0b 01 4a 42 24 01
HMMA #2 (H×H+F→F): cf 02 54 02 00 08 0a 01 ca 43 24 01
HMMA    (H×H+H→H): cf 00 56 04 02 08 04 06 10 62 8c 00
HMMA    (F×F+F→F): cf 02 56 02 00 04 08 09 d4 43 24 01
fma32            : 09 01 1e 05 81 08 02 c0
wait_mem / nop   : 06 80 / 06 00
```

Implemented in `Native/crates/agx/src/isa/agx3.rs` (`Instruction::SimdgroupMma`, `Instruction::Fma32`, `Instruction::Wait`, `audit_text`).
