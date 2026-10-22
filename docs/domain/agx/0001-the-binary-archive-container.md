---
status: draft
verified-on: macOS 27.2 (26B5112a), Metal toolchain 32023 (v27.1.266.1), Apple M2 Pro (applegpu_g14s)
---

# 0001 The binary-archive container

What `MTLBinaryArchive.serialize(to:)` and the offline translator `metal-tt` write, read without Apple's tools
by `Native/crates/agx` (`container.rs`, `macho.rs`). Probes: a one-kernel archive serialised at run time
(`axpy.metalar`, 14,016 bytes) and Basalt's 118 compute pipelines translated offline for four architectures.

## The outer file

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | A serialised archive is a fat file with magic `0xCBFEBABE`, big-endian: one more than the CPU fat magic `0xCAFEBABE`. | First four bytes of `axpy.metalar`; `file(1)` names it a fat MetalLib. | OBSERVED |
| 2 | The fat records are the 32-bit `fat_arch` layout: type, subtype, offset, size, alignment, 20 bytes each, after an 8-byte header. | Two records at `0x08` and `0x1C`; first slice at `0x30` = 8 + 2 × 20. | OBSERVED |
| 3 | One slice is the portable library (CPU type `0x01000017`, AIR64, subtype 13) and one per GPU architecture (type `0x01000013`). | `agxdump axpy.metalar`. | OBSERVED |
| 4 | `metal-tt` asked for one architecture writes a thin GPU Mach-O, no fat header. | `metal-tt -arch applegpu_g14s` output starts `0xFEEDFACF`. | OBSERVED |

## The GPU slice

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 5 | A GPU slice is a 64-bit little-endian Mach-O of file type 13, with a section-less `__AIR_DATA` segment first. | `otool -l` on every corpus file. | OBSERVED |
| 6 | Eight `LC_NOTE` commands, owners `AIR_METALLIB`, `AIR_MODULE`, `AIR_DESCRIPTOR`, `AIR_OBJECT`, `AIR_OBJECT_INDEX`, `AIR_PIPELINE`, `AIR_HASHES`, `AIR_STRTABLE`, each name 16 bytes holding `(u64 table offset, u64 record count)` into `__AIR_DATA`. | 118-pipeline translation: counts 13 libraries (1 + 12 specialised), 118 modules, 110 functions, 118 objects, 118 pipelines. | OBSERVED |
| 7 | Record sizes are 40 (library), 40 (module), 56 (function descriptor), 36 (object), 8 (pipeline) bytes. | Gap between consecutive tables divided by the count, one file. | INFERRED |
| 8 | `__TEXT` holds `__reflection`, `__compute`, `__descriptor` and `__metallib`; `__metallib` embeds the whole input library. | Section table of the 118-pipeline file; per-pipeline files stay ~700 KB because the library is embedded. | OBSERVED |
| 9 | `__compute` is every pipeline's relocatable object (Mach-O file type 1) laid end to end, one per pipeline, at 16-byte-aligned offsets. | 118 Mach-O headers inside the 516 KB `__compute` of the 118-pipeline file. | OBSERVED |
| 10 | Which object belongs to which function is recorded through the object, pipeline and descriptor tables. | Not decoded; the corpus compiles one pipeline per file instead. | UNKNOWN |

## Integrity

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 11 | Neither the archive's `HASH` tag nor `AIR_HASHES` covers the machine code, or neither is checked at load: a kernel whose bytes were edited in a serialised archive loads with `.failOnBinaryArchiveMiss` and runs the edited code. | `axpy` with `fadd32 … 1.5` patched to `3.0` produced `y + a·x + 3.0` on the GPU. See 0006. | HARDWARE-VERIFIED |
