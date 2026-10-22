---
status: draft
verified-on: macOS 27.2 (26B5112a), Metal toolchain 32023 (v27.1.266.1), Apple M2 Pro (applegpu_g14s); macOS 27.2 (26B5101f), Apple M1 (applegpu_g13g)
---

# 0002 Architectures and instruction sets

The CPU subtype of a GPU slice names the part; its low four bits name the instruction set. Probe: one kernel
translated by `metal-tt` for every architecture `applegpu-nt -archs` lists, at a macOS 27 deployment target.

## Subtypes

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | Subtypes: g13d `0x252`, g13g `0x142`, g13s `0x212`, g14d `0x1f2`, g14g `0x192`, g14s `0x1b2`, g15d `0x0b3`, g15g `0x113`, g15s `0x1a3`, g16g `0x193`, g16s `0x1d3`, g17d `0x183`, g17g `0x153`, g17p `0x143`, g17s `0x163`, g18g `0x1c3`, g18m `0x1f3`, g19p `0x1e3`. | Header of each `metal-tt` output; table `agx::arch::KNOWN`. | OBSERVED |
| 2 | g5p, g9g/p, g10p, g11p, g12p, g13p, g14p, g15p, g16p and g18p are listed and refused for a macOS 27 target. | `air-tt: Architectures not supported for deployment target`. | OBSERVED |
| 3 | The M2 Pro's GPU slice is `applegpu_g14s`; the M1's is `applegpu_g13g`. | Slices written by `MTLBinaryArchive` on each machine. | OBSERVED |
| 4 | Low nibble 2 is the `agx2` instruction set (G13, G14), 3 is `agx3` (G15 onwards). | Nibble agrees with the code identity below and with the three LLVM targets `metal-objdump` registers, `agx1`, `agx2`, `agx3`. | INFERRED |

## Code identity across generations

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 5 | G13 (M1) and G14 (M2) receive byte-identical machine code. | All 118 Basalt kernels translated offline for g13g and g14s, and compiled by each machine's own driver: all four sets of `__text` equal. | OBSERVED |
| 6 | G15 and later use a different encoding: the same kernel shares no instruction bytes with its G14 translation, and its prologue is a run of `0x0006` halfwords. | `axpy` for g15g, g16g, g17g. | OBSERVED |
| 7 | G17 differs again from G15 and G16. | `axpy` prologue bytes differ (`0300 0700 …` against `2300 0702 …`). | OBSERVED |
| 8 | The reference disassembler (Dougall Johnson's `applegpu`, written for G13) decodes G14 code without an unknown halfword. | 46,008 instructions over 118 kernels, none unrecognised. | REFERENCE-CHECKED |
| 9 | The agx3 encoding. | First fields in 0007; the rest not studied. | UNKNOWN |
