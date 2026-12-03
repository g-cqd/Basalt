---
status: draft
verified-on: macOS 27.2.1 (26B131), Apple M3 (h15g), ANEC 10.x
---

# 0009 h15g dense task text and INT8 bank layout

Extending [0006](0006-dense-operand-bank-encoding.md) and [0007](0007-dense-task-text.md) to Apple M3 (`h15g`)
and per-channel INT8 (`constexpr_affine_dequantize`) 1x1 convolutions compiled by `ANECompiler.framework` on
macOS 27.2.1 (`26B131`).

## Findings

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | `h15g` shares the exact 16-bank FP16 `__KERN_0` permutation (`[bank:4, col:8, row:4] -> [out:8, in:8]`) of `h14g`. | All four probed shapes (`256x256 S=32`, `64x256 S=64`, `128x256 S=64`, `256x512 S=128`) emitted byte-identical `__KERN_0` payloads between `h14g` and `h15g`. | OBSERVED |
| 2 | `h15g` dense `__TEXT,__text` expands from 408 bytes (`h14g`) to 444 bytes (`+36` bytes), with bank offset/size words remaining at `0x80..0xf8`. | Observed across all four FP16 shapes and the INT8 `256x256 S=32` capture (`__TEXT,__text` size 444 B on `h15g`, 408 B on `h14g`). | OBSERVED |
| 3 | Per-channel INT8 `constexpr_affine_dequantize` (`axis=0`, 1D `tensor<fp16, [Cout]>` scale, `zero_point=int8(0)`) compiles to hardware-quantized `__KERN_0` banks rather than FP16 expansion: total `__KERN_0` drops from 131,072 B to 66,560 B on both `h14g` and `h15g`. | `256x256 S=32` INT8 capture on both targets: 16 banks × `0x1040` (4,160) bytes = 66,560 bytes (`0x80..0xb8` strides by `0x1040`, `0xbc..0xf8` = `0x1040`). | OBSERVED |
| 4 | Each INT8 `__KERN_0` bank (`0x1040` bytes for `256x256`) holds: 16 per-row `fp16` scales (`32 B`), followed by `256 × 16` column-major `int8` weights (`4,096 B`), followed by `32 B` zero padding to 64-byte alignment. | `ane::weights::pack_dense256_int8` reproduces the compiler's 66,560-byte `h15g` `__KERN_0` section byte-for-byte. | REFERENCE-CHECKED |
| 5 | `_ANEClient` direct evaluation (`mapIOSurfacesWithModel:request:cacheInference:error:` + `doEvaluateDirectWithModel:options:request:qos:error:`) runs without extra entitlements on macOS 27.2.1 (`26B131`) and cuts per-eval dispatch latency from ~65.7 µs (XPC) to ~41.1 µs (1.60x faster). | 200-iteration interleaved A/B probe on M3 (`26B131`) and `ANEDirectInt8ZeroCopyTests` in `BasaltANETests`. | HARDWARE-VERIFIED |
| 6 | Wrapping `IOSurfaceGetBaseAddress` / `IOSurfaceGetAllocSize` with `MTLDevice.makeBuffer(bytesNoCopy:length:options:.storageModeShared, deallocator:nil)` shares unified-memory pages directly between Metal GPU commands and ANE evaluation with zero CPU `memcpy`. | `ANEDirectInt8ZeroCopyTests` GPU blit -> `ANECompiledGraph.evaluateInPlace()` matches standard `execute()` bit-for-bit on M3. | HARDWARE-VERIFIED |

Implementation: `Native/crates/ane/src/weights.rs` (`pack_dense256_int8`), `Sources/CBasaltANE/CBasaltANE.m`, `Sources/BasaltANE/Lowering/MILLowering.swift`, `Sources/BasaltANE/Runtime/ANECompiledGraph.swift`.
