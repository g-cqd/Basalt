---
status: draft
verified-on: macOS 27.2 (26B5112a), ANEC 10.205.4, 27 captures; macOS 27.2 (26B5101f), ANEC 10.203.3; macOS 26.7.1 (25G241), ANEC 9.510.0
---

# 0003 The HWX container

Reader: `Native/crates/ane`, command `anedump`. All executable and unknown-command payloads remain opaque;
the reader is not an instruction decoder or a model executor. Capture route: [0002](0002-capturing-a-compiled-program.md).

## Header and commands

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | Captured HWX begins with little-endian magic `0xBEEFFACE` and a 32-byte, eight-u32 header resembling Mach-O's 64-bit header. Ordinary `file` identifies it only as data and `otool` refuses it as an object file. | All 29 retained files; independent Python struct reads. Field names below are borrowed from Mach-O, not proof that all Mach-O semantics carry over. | OBSERVED |
| 2 | Header fields at offsets 4/8/12/16/20/24/28 are CPU type, CPU subtype, file type, command count, command-area size, flags and reserved, respectively. | Consistent load-command walks over the corpus; CPU field 0x80, subtype 4/5/6 for h13g/h14g/h15g, file type 2, flags 0x200000, reserved 0. CPU generation names beyond these observations are not decoded. | INFERRED |
| 3 | Commands begin at 0x20, each with u32 ID and u32 byte length. The declared command-area size excludes the header. Lengths in these captures are multiples of eight; walking the declared count consumes the area exactly. The h14g add capture has 13 commands, the M3's older-compiler capture 12. | `structure.tsv`, Python oracle and Rust reader agree on all boundaries. | OBSERVED |
| 4 | IDs 0x19, 0x2, 0x31 and 0x8 carry segment records, a symbol-table descriptor, inline notes and compiler identification text, respectively. IDs 0x4 and 0x40 remain opaque. | Decoded names, bounded offsets and readable payloads across the corpus; unknown command IDs remain available as raw bytes in the reader. | OBSERVED |
| 5 | The fields and semantics of the large 0x4 records and the two 0x40 records. | Mach-O-like IDs are insufficient evidence. No decoder implemented. | UNKNOWN |

## Segments, sections and symbols

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 6 | Command 0x19 follows the 72-byte segment_command_64 layout and 80-byte section_64 record layout. | Segment/section names, virtual extents, file extents and section counts consistently decode with these layouts. | OBSERVED |
| 7 | The add program has `__PAGEZERO`, two separate `__FVMLIB` segments, and `__TEXT`. The first FVMLIB section is `__const`, the second `__data`. Neither has file bytes: both segments declare file size zero. | All retained add captures. The Rust reader returns None for these section payloads rather than reading bytes at file offset zero. | OBSERVED |
| 8 | In the h14g add capture, FVMLIB sections have addresses 0x30000000 / 0x30004000, size 0x2000, flags 0x21 / 0x23. `__TEXT` begins at virtual 0x30008000, file 0x4000, and spans 0x8000 file bytes. | `corpus/h14g/add.hwx`; golden section table. These values are a fixture, not universal constants. | OBSERVED |
| 9 | `__TEXT,__text` in that fixture is 260 bytes at file 0x4000; `__TEXT,__const` is 0x4000 bytes at 0x4140. | Independent extraction and Rust reader agree. Section flags 0x28 and 0x26 are retained without assigning meanings. | OBSERVED |
| 10 | The bytes named `__text` are all hardware instructions, with a fixed instruction width. | Neither instruction boundaries nor the division between instructions, descriptors and control data has been established. The add/square/relu/scale differential corpus is a starting point, not an ISA. | UNKNOWN |
| 11 | Some programs introduce more sections: the h14g tanh capture contains `__kern_0` (128 bytes). | Captured corpus and segment records. Its interpretation is not yet established. | OBSERVED |
| 12 | Command 0x2 uses four u32 values (symbol offset/count, string offset/size), 16-byte nlist_64-shaped entries, and a NUL-terminated string table. | All 29 files; input/output symbols `x` and `y` have type 0x0f and section ordinals 1 and 2. Other entries contain STABS-like type/shape text. Raw symbol fields are preserved. | OBSERVED |
| 13 | All symbol values are addresses. | Debug records include values of zero and type/shape descriptions; the reader intentionally does not resolve every value to a section. | UNKNOWN |

## Inline notes and compiler identity

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 14 | Command 0x31 has a 16-byte owner at +8, u64 payload offset at +24 and u64 size at +32. Unlike standard Mach-O LC_NOTE, the offset is relative to the command, and the payload lies inside it. | `src model info` offset 40 and size 27 resolves to the coremltools version text only under this interpretation; bounded command-relative parsing across all retained files. | OBSERVED |
| 15 | ANEC 10.205.4 and 10.203.3 add captures carry `src model info` and `rt.version`; the latter has four bytes `01 00 01 00`. ANEC 9.510.0's capture has only the source note. | Local and remote captures, tests pin both cases. Meaning of the version bytes is not established. | OBSERVED |
| 16 | Command 0x8 begins with NUL-terminated identification text at +8, including `ANEC v1`, compiler version, target/compilation flags and input/output paths. | Reader output and raw strings. Source/output paths explain why recompiling to another directory does not promise whole-file equality. | OBSERVED |

## Reader verification

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 17 | The structural reader agrees with an independent Python decoder over 27 compiler outputs (nine MIL programs, three targets). | `golden_hwx.py` produces command/section/note boundaries, symbol counts and text lengths/hashes; Rust tests compare every row. Whole-file SHA-256 inventory accompanies the corpus. | REFERENCE-CHECKED |
| 18 | Truncated/corrupt inputs fail as errors rather than unchecked access. | Every truncation of a 49,152-byte add file; oversized counts, offsets, unterminated strings, command-relative note mutations; 12,850 random short inputs and sparse full-file mutations. Duplicate symbol-table commands are refused by reader policy; disabling that check made its regression test fail. Symbol names borrow the input rather than allocating repeated strings. The shared byte reader and both Rust crates forbid unsafe. | REFERENCE-CHECKED |
| 19 | The reader handles the two retained remote captures and passes release lint/tests on M1, M2 Pro and M3. | Rust 1.97.1 on M1 and 1.99.1 on M2 Pro/M3; remote HWX compiler versions 10.203.3 and 9.510.0. | OBSERVED |

The parser bounds every command by the command area, each section by its parent segment and the input,
and each symbol/string table by the input. It does not validate instruction semantics, signatures, target
compatibility or every unknown field. A parsed file is not necessarily runnable.
