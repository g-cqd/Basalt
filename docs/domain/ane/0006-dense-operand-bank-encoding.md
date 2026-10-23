---
status: draft
verified-on: offline ANEC10.205.4 targeth14g on M2 Pro macOS27.2 (26B5112a)
---

# 0006 Dense operand-bank encoding

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | The captured equivalent rank2 matmul and1x1 convolution share executable bytes. | Both __TEXT,__text sections are408 bytes with SHA256c6b4d3d6af41cdfdea7d8d48460cfbcf67ca9b0de2b5904ed21bbc392a84b891. The16KiB constants are zero and their131072-byte kernel payloads also agree. | OBSERVED |
| 2 | In these programs __KERN_0 contains packed operand data, not another131072 bytes of decoded instructions. | Two normal-half tag passes locate each of65536 original weights exactly once; real1/2 weights reproduce the same layout. | OBSERVED |
| 3 | Sixteen banks each hold sixteen output rows, transposed across256 input columns. | Independent paired tags recover all positions; physical bits [bank4,column8,row4] map to logical [output8,input8]. | OBSERVED |
| 4 | Rust can generate the compiler's complete operand payload without copying a permutation table. | ane::weights::dense256 and anepack implement the bit transform; both tag payloads and real matmul/conv payloads match byte-for-byte. | REFERENCE-CHECKED |
| 5 | The encoder preserves source bits and refuses another shape length. | Checked131072-byte input, checked two-byte source/destination ranges, inverse transform and wrong-length refusal. | OBSERVED |
| 6 | This establishes the general ANE ISA, every weight layout, or edited-code execution. | Not established. Instruction/configuration boundaries and the precompiled loading refusal remain separate open problems. Only this h14g dense256 operand layout is implemented. | UNKNOWN |

Implementation: Native/crates/ane/src/weights.rs and bin/anepack.rs.
Controls and reproduction: Native/crates/ane/tests/dense256/README.md.
