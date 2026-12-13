---
kind: domain
status: reviewed
verified-on: macOS 27.2 (AppleNeuralEngine private ANECCompile offline compiler, h17g vs h18 vs h18g vs h19)
---

# 0013 ANE h18g (M6) and h19 (A20) Runtime Segment and Dual-Page HWX Layout

Extends [0012](0012-full-ane-lineage-a11-to-m6-a20-and-watch-hwx-subtypes.md) with the container and `__TEXT,__text` structure of `0xBEEFFACE` HWX binaries targeting `h18g` (M6) and `h19` (A20), both emitted with Mach-O subtype `0x0b`.

## 1. Empirical Claims

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | `h18g` and `h19` (`subtype 0x0b`) replace the legacy `__FVMLIB` (`__const`/`__data`) load-command structure (`ncmds = 16-17` on `h17g`/`h18`) with a compact `ncmds = 7-8` Mach-O layout introducing a new `__RUNTIME,__runtime` segment at file offset `0x04000` (`3040-3480 B`, header `18 00 00 00 18 00 00 00 ...`). | Differential `ANECCompile` compilation of identical `add` and `swiglu` MIL programs across `h17g`, `h18`, `h18g`, and `h19` (`81,920 B` `add` and `98,304 B` `swiglu` vs `65,536 B`/`81,920 B` on `h18`). | OBSERVED |
| 2 | The 33x expansion of `__TEXT,__text` on `h18g`/`h19` (`316 B -> 16,704 B` on `add`, `504 B -> 16,968 B` on `swiglu`) is a 16 KiB-page-aligned dual-page layout: Page 0 (`0x0000..0x0200`) retains the exact TD header and descriptor size of `h18`, `0x0200..0x4000` is zero-padded, and Page 1 (`0x4000..0x4140` or `0x4000..0x4248`) carries a second shadow/extended descriptor block. | Byte-span scan of `__TEXT,__text` on `add@h18g`/`add@h19` (`[('0x0', '0x140', 320), ('0x4000', '0x4140', 320)]`) and `swiglu@h18g`/`swiglu@h19` (`[('0x0', '0x200', 512), ('0x4000', '0x4130', 304), ('0x4140', '0x4248', 264)]`). | OBSERVED |
| 3 | The `__KERN_0,__kern_0` custom-kernel microcode section (`128 B`, prefix `1a c9 00 7c 00 00 00 7c cd 98 5e 9c ...`) emitted for `swiglu` is 100% bit-identical across `h17g` (`0x09`), `h18` (`0x0a`), `h18g` (`0x0b`), and `h19` (`0x0b`), shifting only in file offset (`0x10000 -> 0x14000`) to accommodate the second `__TEXT,__text` page. | Byte-for-byte comparison of `__KERN_0,__kern_0` across all four compiled HWX binaries. | OBSERVED |

## 2. Significance for `BasaltANE`

- `BasaltSilicon` and `BasaltANE` parsers targeting `subtype 0x0b` (`h18g`/`h19`) must locate `__RUNTIME,__runtime` alongside `__TEXT,__text` and account for the 16 KiB-aligned dual-page TD descriptor layout (`0x0` and `0x4000`) rather than assuming a single contiguous TD stream.
