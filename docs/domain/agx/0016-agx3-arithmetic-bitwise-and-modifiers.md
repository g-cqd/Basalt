---
status: draft
verified-on: macOS 27.2.1 (26B131), Metal toolchain 32023 (v27.2.47.0), Apple M3 (applegpu_g15g)
---

# 0016 AGX3 arithmetic, bitwise, and modifier encodings

Continuing [0007](0007-agx3-first-findings.md) on Apple M3 (`applegpu_g15g`): 24 minimal compute kernels
differing in a single scalar operator were translated via `metal-tt -arch applegpu_g15g -platform_version macos 27.0 27.0`,
diffed against `noop` and `add_ab`, and then patched byte-for-byte into fresh `MTLBinaryArchive` images and executed
in one fresh process per variant (`run_one.swift`) on the M3 GPU.

## Verified instruction forms (`_agc.main` body)

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | 6-byte register-register `fadd32` and `fmul32` have encoding `[0x09, srcA, op, srcB, 0x00, mod]` where `op = 0x1c` is `fadd32` and `op = 0x1d` is `fmul32`. | Patching byte `+0x32` of `k_add_ab` from `0x1c` to `0x1d` changed `[8.0, -2.0, -2.5, 0.5]` to `[15.0, -8.0, -1.5, -3.0]` on M3. | HARDWARE-VERIFIED |
| 2 | Bit 3 of byte 5 (`0xc8` vs `0xc0`) negates `srcB` on both `fadd32` and `fmul32`. | Patching `0xc0` to `0xc8` on `k_add_ab` (`fadd32`) produced `[2.0, 6.0, -3.5, -3.5]` (`b - a`); on `fmul32` (`0x1d`) produced `[-15.0, 8.0, 1.5, 3.0]` (`-(a * b)`). | HARDWARE-VERIFIED |
| 3 | Bits 0..2 of byte 5 in the `0x09` `fadd32` form (`0xc1`, `0xc2`, `0xc4`) zero one input operand (pass-through of `a` for `0xc1`, `b` for `0xc2`/`0xc4`), and bit 4 (`0xd0`) zeroes the output. | Fresh-process M3 sweep of `byte5 in {0xc0, 0xc1, 0xc2, 0xc4, 0xc8, 0xd0, 0xe0}` on `a = [3,-4,0.5,2]`, `b = [5,2,-3,-1.5]`. | HARDWARE-VERIFIED |
| 4 | 6-byte register-immediate `fadd32` and `fmul32` use `[0x09, lit6, op, src, 0x80, 0xc0]` where `op = 0x14` (`fadd32`) and `op = 0x15` (`fmul32`), and `lit6` is the 6-bit unsigned float literal of [0007](0007-agx3-first-findings.md). | Patching `k_add_c15` (`09 b9 14 01 80 c0`) to `09 c9 15 01 80 c0` computed `a * 3.0 = [9.0, -12.0, 1.5, 6.0]` on M3. | HARDWARE-VERIFIED |
| 5 | 6-byte `fmax32` and `fmin32` use `[0x12, srcA, 0x1e, srcB, sel, 0xc0]` where `sel = 0x00` is `fmax32` and `sel = 0x01` is `fmin32`. | Patching byte 4 of `k_max_ab` from `0x00` to `0x01` computed `fmin(a, b) = [3.0, -4.0, -3.0, -1.5]` on M3. | HARDWARE-VERIFIED |
| 6 | 10-byte 32-bit bitwise ops use `[0x0b, srcA, op, srcB, subA, subB, 0x00, 0x80, 0x00, 0x00]`: `(0x1e, 0x02, 0x08)` is `xor`, `(0x1f, 0x00, 0x00)` is `and`, `(0x1f, 0x02, 0x08)` is `or`. | Fresh-process M3 execution of `k_ixor_ab` patched to each tuple on IEEE-754 bit patterns `[0x3f800000..0x40800000]` returned exact bitwise `xor`, `and`, and `or`. | HARDWARE-VERIFIED |
| 7 | Every translated `applegpu_g15g` compute kernel terminates with the 2-byte `stop` encoding `0x0e 0x00`, matching AGX2's `stop` length while differing from AGX2's `0x88 0x00`. | Observed at the end of all 24 translated M3 compute kernels (`noop` through `ior_ab`). | OBSERVED |

Implementation: `Native/crates/agx/src/isa/agx3.rs` and `Native/crates/agx/tests/agx3_instructions.rs`.
