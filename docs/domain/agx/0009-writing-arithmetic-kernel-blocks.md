---
status: draft
verified-on: applegpu 28dd80468d4a6c94fa4dac34ed488196f5fedc5f; M1 macOS 27.2 (26B5101f), M2 Pro macOS 27.2 (26B5112a)
---

# 0009 Writing arithmetic kernel blocks

The next step beyond editing a literal: `Native/kernels/agx2/*.agx` contains hand-written arithmetic
programs, assembled by `agxasm` and executed inside an owned compiler-generated I/O/metadata shell.
This is a bounded bootstrap to direct kernel authoring, not a complete kernel compiler or an ANE assembler.

## Typed arithmetic and block construction

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | Canonical register operands distinguish general/uniform and 16/32-bit files, source cache/discard hints, destination cache hints, and independent absolute/negate modifiers. | `agx2_operand.rs`; 3936 independently generated reference assembly cases across fadd16/32, fmul16/32, fmadd16/32, including register-range edges, literals and modifiers. Exact bytes match. | REFERENCE-CHECKED |
| 2 | The canonical subset refuses out-of-range registers, uniform destinations, hints on uniforms/literals, fp32 registers in fp16 forms and conflicting/repeated modifiers. | Typed operand guards and malformed-source tests; these deliberately do not accept every bit pattern the raw field editor can express. | REFERENCE-CHECKED |
| 3 | Plain decimal literals are accepted only when exactly representable, without silently rounding the source through a host float parser. | Integer decimal comparison against literal units of 1/64; all 256 literal strings, signed zero and trailing-zero tests. 1.000000001 and 0.50000000000000001 are refused rather than becoming 1 and 0.5. | OBSERVED |
| 4 | Encoding chooses the shortest form unless `.long` is explicit; arithmetic blocks receive no implicit padding. | Reference byte comparisons for both length choices; two independently assembled 14-byte examples. Source and raw-code limits are 1 MiB, instruction count 65536. | REFERENCE-CHECKED |
| 5 | The code-buffer splice preserves all neighbors and refuses a wrong preimage, growth, noninstruction starts, incomplete arithmetic, padding and nonarithmetic region contents. | `agx2_block.rs` and tests, including a matching byte sequence inside an earlier instruction; CLI refuses output overwrite and invalid source before creating output. | OBSERVED |
| 6 | These checks prove register liveness, ABI/resource compatibility, hazard correctness, branch relocation or arbitrary operand semantics. | Not implemented. Register allocation and lifetime hints are explicit; control flow and memory instructions are outside the textual assembler. | UNKNOWN |

## Hand-written compute on hardware

The owned source `agx-axpy.metal` declares two buffers and a scalar. Its observed AGX2 shell loads
x into r0 and y into r2, exposes a as u6, waits for loads, executes 14 arithmetic bytes, then stores r0.
The capture script refuses another compiler lowering instead of guessing new register bindings.

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 7 | The two arithmetic instructions can be replaced entirely by typed assembly while retaining the compiler's I/O and metadata shell. | `capture-agx2-kernels.py`: extract text, verify the exact original 14-byte sequence, assemble source, checked equal-size splice, load the resulting archive with failOnBinaryArchiveMiss in a fresh process. | HARDWARE-VERIFIED |
| 8 | `abs-affine-clip.agx` computes clamp(0.5 * (a * abs(x) - y), 0, 1) on the tested domain. | M1/M2 Pro, a=1.5, 4096 varied signed dyadic x/y pairs per machine; every output matches the independent binary64 calculation exactly. These bounded operations are exact in binary32 too. | HARDWARE-VERIFIED |
| 9 | `product-affine.agx` computes a * (x * y) - 1.5 on that domain. | Same machines/grid, 4096 outputs per machine; no mismatches. The final assembly instruction is an FMA, but these exact inputs do not distinguish fused from unfused rounding. | HARDWARE-VERIFIED |
| 10 | Correct results are from the new code, not silent source recompilation. | 16384 hand-assembled output words in total; each block differs from the unedited source-kernel control at more than 4000 inputs per machine. The separately checked source control also matches exactly. | HARDWARE-VERIFIED |
| 11 | The numerical hardware regression can detect a wrong rule. | Temporarily changing its independent clip oracle coefficient from 1.5 to 1.25 made the test fail; restoring it made the suite pass. The production host model oracle was untouched. | OBSERVED |
| 12 | The refactored live probe retains the earlier literal/edit behavior. | A fresh local 288-case capture reproduces every earlier literal/modifier result byte for byte. ASan separately exercised a live 4096-output assembly kernel without host memory findings; output matches the ordinary capture. | OBSERVED |
| 13 | This generates complete kernels without Metal, owns the I/O ABI/metadata, supports AGX3 or has executed edited ANE instructions. | None of those are established. Rust tests also pass on M3, but the live AGX2 probe explicitly refuses AGX3. | UNKNOWN |

Assembly sources and usage: `Native/kernels/agx2/README.md`. Complete original/patched archives, source,
code buffers, input/output arrays, compiler-shell control and checksums:
`Native/crates/agx/tests/hardware/handwritten`. Tests read those captures without submitting GPU work.
No speed, memory-footprint, energy or optimisation benefit is claimed by these correctness experiments.
