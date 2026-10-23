---
status: draft
verified-on: offline ANEC 10.205.4, target h14g, M2 Pro macOS 27.2 (26B5112a); nothing here is executed
---

# 0007 Dense task text

The 408-byte `__TEXT,__text` section of a compiled 1x1 convolution (or rank-2 matmul; byte-identical,
domain/ane 0006) is a table of 32-bit little-endian words. Words that vary with shape were located
by compiling 210 shapes and diffing; rules were fitted, then checked against shapes compiled afterwards.

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | Words 0x80..0xb8 are the start offsets of weight banks 1..15, 0xbc..0xf8 the sixteen bank sizes, with bank size Cin*Cout/8 bytes. | Exact on all 202 supported shapes. Agrees with the 16-bank layout of 0006 (each bank holds Cout/16 rows). | OBSERVED |
| 2 | 0x104 is Cin, 0x108 is Cout, 0x100 and 0x10c are 0x10000 OR S. | Exact on all 202. | OBSERVED |
| 3 | The sequence tile is min(S,128): row bytes (0x140) are 2*tile and plane bytes (0x144,0x148,0x14c,0x154) are 2*tile*Cin. | Exact on all 202, including S=48,80,96,112,160,192 that are not powers of two. | OBSERVED |
| 4 | 0x12c and 0x16c are 2S rounded up to 64; 0x118 is 0x200005 for S<=64 else 0x200001; 0x110 is min(ceil(log2(Cout/16)), 5 for S<=64 else 4). | Refitted on the second set after the first-set rules failed; exact on all 202. The role of these tiling words is inferred from correlation only. | INFERRED |
| 5 | The rules predict unseen shapes. | 48 shapes compiled after the rules were frozen (Cin 128,448,576; Cout 256,448,576,896; S 32,80,112,160): 48/48 exact on every word except 0x14. Only this set is a true hold-out. | REFERENCE-CHECKED |
| 6 | Word 0x14 follows a closed form. | No. It tracks (weight + activation bytes)/64KiB with per-tile rounding, symmetric in Cin/Cout, but is not a function of Cin*Cout and S alone; the best affine-floor fit misses 34 of 202. The generator takes it as an input. | UNKNOWN |
| 7 | The remaining 45 non-zero words are shape independent. | Constant across all 202 shapes. Their meaning is not decoded; they are copied into an embedded skeleton, not derived. | OBSERVED |
| 8 | Words 0x180 and 0x18c depend on the I/O tensor names, not the shape. | They flip together exactly when the output name sorts before the input name (x/a, x/w2, z/y, b/a flip; x/y, x/z, x/x2, a/b do not). Generator takes this as IoOrder; 64 output-first captures reproduce exactly. The ordinary JIT's `race_` output names sort before `x`. The hardware meaning (probably slot assignment) is inferred. | OBSERVED |
| 9 | Weight values do not change the text. | The original JIT-exported program (weights 1..2) and the sweep (weights 1.0) differ only in the two I/O-order words above; the generator reproduces the exported text byte for byte. | OBSERVED |
| 10 | Outside the sampled domain the compiler emits a different structure, so the rules do not apply there. | Cout=128 gives 404 bytes; Cin*Cout above 524288 changes further words (768x768, 1024x1024) and 1024x1024 at S=256 gives 772 bytes. The generator refuses these rather than extrapolating. | OBSERVED |
| 11 | Generated text is valid for the hardware. | Never executed: loading an edited or generated HWX is refused by the system on this build (domain/ane 0003), and no entitlement or security change is made. Byte equality with the compiler is the only check. | UNKNOWN |

Implementation: Native/crates/ane/src/descriptor.rs (DenseShape, anepack dense-text). The test
reproduces all 202 captures byte for byte; perturbing one rule (S threshold 64 to 96) was confirmed
to fail it. Captures and method: Native/crates/ane/tests/descriptor/README.md.
