---
status: draft
verified-on: macOS 27.2 (26B5112a), Metal toolchain 32023 (v27.1.266.1), applegpu_g14s
---

# 0005 AGX2 instruction encoding

The structural rules of the G13/G14 instruction set: how an instruction is recognised, how long it is, where
its fields lie. The table in `Native/crates/agx/src/isa/agx2_table.rs` is generated from Dougall Johnson's
`applegpu` (BSD-3-Clause, commit `28dd8046`) by `Native/tools/export_agx2_tables.py`; the Rust decoder is held
to that reference by `tests/agx2_structure.rs` over the corpus in `tests/corpus/g14s`.

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | Instructions are 2 to 12 bytes, always even, little-endian. | Reference forms: lengths 2, 4, 6, 8, 10, 12. | REFERENCE-CHECKED |
| 2 | A form is recognised by a mask and constant bits over the instruction masked to its own length; forms are tried in a fixed order and the first match wins. | 161 forms; no form overrides the rule; Rust and reference agree on every one of 46,008 corpus instructions. | REFERENCE-CHECKED |
| 3 | A variable-length form has two lengths and one bit, at a form-specific position (usually 15), selecting the long one. | Exported `sizes` / `length_bit`; agreement as above. | REFERENCE-CHECKED |
| 4 | Basalt's kernels use 42 of the 161 forms, as 17,692 distinct instruction words. | `tests/corpus/g14s/words.tsv`. | OBSERVED |
| 5 | The commonest forms in Basalt's code are `iadd` (12,728), `bitop` (4,078), `bfeil` (2,594), `icmpsel` (1,938), `get_sr` (1,839), `device_load` (1,719). | Golden corpus counts. | OBSERVED |
| 6 | A zero 32-bit word starts padding, which runs over zero halfwords; nothing in the corpus is unrecognised. | 118 padding runs, one per kernel, at `0x0` or `0x40`; zero unknown halfwords. | OBSERVED |
| 7 | `fadd32 rD, rS.discard, imm` carries an 8-bit float immediate: `1.5` encodes `2a81c0820300`, `3.0` encodes `2a81c0820001`. | Reference assembler; executing the `3.0` form on the GPU added 3.0. | HARDWARE-VERIFIED |
| 8 | A complete interpretation of operand fields (register files, `.cache` and `.discard` hints, addressing and every arithmetic form) is not yet established by this project. | `words.tsv` retains the reference's text; roadmap 0016. The first literal/modifier subset is now independently checked and exercised on hardware in 0008, but there is still no complete operand renderer. | UNKNOWN |
