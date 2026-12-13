---
kind: domain
status: reviewed
verified-on: macOS 27.2 (ANECompiler.framework ANECCompile), offline sweep of 102 candidate targets across MIL opsets ios13..ios27
---

# 0012 Full Apple Neural Engine Lineage (A11–A20, M1–M6, and Apple Watch S6–S11+)

Extends [0002](0002-capturing-a-compiled-program.md), [0003](0003-the-hwx-container.md), and [0011](0011-native-neon-hwx-compiler-and-amx-extended-isa.md) across every Apple Neural Engine target accepted by `ANECompiler.framework` (`ANECCompile`) on macOS 27.2, plus legacy CoreML/MIL-only A11–A13 generations.

## 1. Empirical Claims

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | Direct `ANECCompile` accepts 38 target strings across 10 distinct `0xBEEFFACE` HWX `cpusubtype`s (`cputype == 0x80`): `0x00` (`m10`), `0x04` (`h13`/`h13g`), `0x05` (`h14`/`h14g`), `0x06` (`h15`/`h15g`), `0x07` (`h16`/`h16g`), `0x08` (`m11`), `0x09` (`h17`/`h17g`), `0x0a` (`h18`/`h18p`), `0x0b` (`h18g` & `h19`/`h19p`), and `0x11` (`m12`). | Exhaustive 102-candidate `ANECCompile` sweep (`h10..h20 × {∅,p,g,s,d,c,m}` and `m9..m13 × {∅,p,g,s,d}`) compiling SwiGLU MIL 1.3. | OBSERVED |
| 2 | `h10` (A11), `h11` (A12), and `h12` (A13) are not accepted by macOS 27 `ANECCompile` and must be targeted via portable CoreML/MIL (`ios15` opset, lowering `silu(x)` to `mul(x, sigmoid(x))`). | Sweep return codes + CoreML legacy opset compatibility. | OBSERVED |
| 3 | `ANECCompile` accepts MIL opsets `ios15`, `ios16`, `ios17`, `ios18`, and `ios19` (rejecting `ios13`, `ios14`, `ios26`, `ios27`). | Live opset matrix probe on `h15g`, `m10`, `h13g`, `h16g`, `h17g`, `h18g`, `h19p`, `m12`. | OBSERVED |
| 4 | On both Gen 16 (`h16`, A17 Pro / M4, `subtype 0x07`) and Gen 17 (`h17`, A18 / M5, `subtype 0x09`), phone and Mac targets emit 100% byte-identical `__TEXT,__text` (`496 B`: `925b52c8` on `h16*`, `1d581f89` on `h17*`). | SHA-256 comparison across `h16`/`h16p`/`h16g`/`h16s`/`h16c` and `h17`/`h17p`/`h17g`/`h17s`/`h17d`/`h17c`. | OBSERVED |
| 5 | Gen 18 Mac (`h18g`, M6) & Gen 19 (`h19`/`h19p`, A20) share `cpusubtype = 0x0b (11)` and exhibit a major ANE ISA overhaul where SwiGLU `__TEXT,__text` expands from `504 B` (`h18` phone, `0x0a`) to `16,968 B`. | Decoded `0xBEEFFACE` Mach-O `__TEXT,__text` section sizes for `h18` (`504 B`) vs `h18g` (`16,968 B`) and `h19` (`16,968 B`). | OBSERVED |
| 6 | Apple Watch ANE generations compile offline under `m10` (`0x00`, `748 B`), `m11` (`0x08`, `432 B`), and `m12` (`0x11`, `476 B`). | Decoded `0xBEEFFACE` HWX captures for `m10`, `m11`, `m12`. | OBSERVED |

## 2. Implementation in `BasaltSilicon` & `BasaltANE`

- `ANEArchitecture.swift`: Added `ANEMILOpset`, `ANEISAGeneration`, and `ANEArchitecture.known` (33 parts across all 13 generations from `h10` to `h19` and `m10`–`m12`) with exact `hwxSubtype` classification.
- `MILEmitter.swift` / `MILLowering.swift`: Added target-aware opset selection (`ios15`..`ios19`) via `BasaltSilicon.ANEArchitecture`.
