---
status: draft
verified-on: macOS 26.7.1 (25G241), Metal toolchain 32023 (v27.1.266.1), Apple M3 (applegpu_g15g)
---

# 0007 AGX3, first findings

The G15+ instruction set, studied by difference: the same kernel compiled with one constant changed, and the
changed bytes written into the M3's own compiled kernel and run (the method of 0006). Nothing here comes from a
reference; every byte meaning below was read off the hardware.

## The machine and its code

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | The M3's GPU slice is `applegpu_g15g` (subtype `0x113`, nibble 3). | `MTLBinaryArchive` serialised on the M3. | OBSERVED |
| 2 | The M3's driver emits exactly `metal-tt`'s translation at the same deployment target. | 118 Basalt kernels, library built for macOS 26, translated at `-platform_version macos 26.0 26.0`: all identical. | OBSERVED |
| 3 | The deployment target changes the code: 27 of the 118 kernels differ between macOS 26 and macOS 27 translations for g15g. | Same comparison against the macOS 27 corpus: 91 identical. A corpus is valid only for the target it was built at. | OBSERVED |
| 4 | A library built for a macOS 27 target does not load on macOS 26. | `deployment target (0x00020009) … not supported on this OS`. | OBSERVED |
| 5 | Kernel layout matches AGX2's: `_agc.main.constant_program` at `0x0`, `_agc.main` at `0x40` or `0x80`. | `agxdump` on M3 archives. | OBSERVED |

## The 8-bit float immediate of a floating-point add

`y[i] = fma(a, x[i], y[i]) + c` compiled with `c` = 0.5, 1.25, 1.5, 2.0, 3.0 differs in one byte, `0x79` of the
`__text` (`c209 b9 1401` for 1.5). Each of the 128 values with bit 0 set was written there and run on the M3.

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 6 | Edited AGX3 code runs: the 1.5 byte `b9` rewritten to `c9` added 3.0. | `[13.5, 25.5, 37.5, 49.5]` → `[15.0, 27.0, 39.0, 51.0]` on the M3. | HARDWARE-VERIFIED |
| 7 | With bit 7 set, bits 6..1 are an unsigned 6-bit float: exponent bits 6..4, bias 3, mantissa bits 3..1, value `(1 + m/8)·2^(e−3)`, and `m/32` when `e = 0`. No infinity or NaN; the largest value is 30 (`ff`), the smallest non-zero 1/32 (`83`). | All 64 values read back exactly: `83`=0.03125 … `8f`=0.21875, `91`=0.25, `b1`=1, `c1`=2, `e1`=8, `ff`=30. | HARDWARE-VERIFIED |
| 8 | With bit 7 clear the operand contributes exactly 0, whatever the loaded registers hold. | All 64 values gave `y + 0` with `x = 7`, `y = 100`, and 0 with every input 0. | HARDWARE-VERIFIED |
| 9 | Whether bit 7 clear selects a zero constant or another operand kind, and what bit 0 means. | Not distinguished by this probe. | UNKNOWN |
| 10 | The same field in AGX2 (G13/G14) has the same format. | The reference assembler encodes 1.5, 0.5, 2.0, 3.0 and 0.25 in AGX2 and refuses 100.0, consistent with an 8-bit form; not swept on the hardware. | INFERRED |

## A trap for every edit-and-run probe

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 11 | Within one process, a pipeline for a function is served from the first one built: edits loaded later from another archive never run. | A 128-value sweep in one process returned the first value's result for all 128; one process per value returned each value's own. | HARDWARE-VERIFIED |
