---
status: draft
verified-on: applegpu 28dd80468d4a6c94fa4dac34ed488196f5fedc5f; M1 macOS 27.2 (26B5101f), M2 Pro macOS 27.2 (26B5112a)
---

# 0008 Checked encoding and float literals

`Native/crates/agx/src/isa/agx2_edit.rs` is a field-level encoder and fixed-length editor, not a full
semantic assembler or compiler. `agx2_immediate.rs` handles one operand representation. Neither module
loads or executes its input; the explicit Swift hardware probe does that separately.

## Encoding boundary

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | An accepted input is exactly one complete recognised AGX2 word, with neither implicit zero-filled extension bytes nor trailing data. | `Encoding::from_bytes`; every truncation of the controlled six-byte word and an extra-byte case are refused. | REFERENCE-CHECKED |
| 2 | Fixed-length edits preserve all unmentioned bits, including unnamed bits. Unknown, overflowing, repeated or overlapping fields and extension growth are refused. | Exact round trips over all 17,692 distinct corpus words and their complete field sets; explicit unnamed-bit test; 15,000 arbitrary byte buffers and varied field values. | REFERENCE-CHECKED |
| 3 | Construction from a complete logical-field list reproduces the reference's encoding at the requested declared length, with unnamed bits zero. | 10,760 independent reference patches across short/long baselines of fadd16/32, fmul16/32 and fmadd16/32; constructor and editor both compared byte for byte. Reference shortening is disabled for this fixed-length comparison; growth is refused. | REFERENCE-CHECKED |
| 4 | Structural acceptance proves register legality, resource bindings, hazard correctness or executable semantics for every field combination. | No such validator exists. The encoder checks representation and recognition only; many structurally expressible combinations are not tested on hardware. | UNKNOWN |
| 5 | This is a complete operand renderer, assembler, optimiser or compiler for AGX2, or supports AGX3 encodings. | Only logical fields and the floating literal codec are implemented; register spelling, instruction selection, scheduling, allocation and semantic validation remain open. | UNKNOWN |

## Floating literals and two modifier fields

For an 8-bit AGX2 literal, let `s = bit7`, `e = bits6...4`, `f = bits3...0`. The reference expansion is
`(-1)^s * f/64` when e=0, otherwise `(-1)^s * (16+f) * 2^(e-7)`. The operand tag selecting a literal is a
separate field; arbitrary eight-bit fields cannot be interpreted as floats merely because they fit.

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 6 | The formula expands all 256 encodings exactly to binary32; the inverse refuses approximation and preserves both zero signs. | Independent applegpu golden table, all 256 expansion/inverse tests; nonliteral finite values, infinities and NaN are refused. | REFERENCE-CHECKED |
| 7 | In the tested fadd32 lowering, setting literal field B to each of 0...255 produces the expected finite addition results. | 256 fresh-process variants per GPU, four outputs each, M1 and M2 Pro; bit-exact comparisons in `agx2_hardware.rs`. Addition to +0 does not independently establish the literal's zero sign. | HARDWARE-VERIFIED |
| 8 | In this lowering, modifier bit0 applies absolute value, then bit1 negates; this works on the register A and literal B fields. S clamps the result to [0,1]. | All 32 combinations of Am=0...3, Bm=0...3 and S=0...1 per GPU, coefficient 1.5, inputs 0/-0.5/0.25/-100. | HARDWARE-VERIFIED |
| 9 | The source-operand modifiers and saturation have the same rules for NaN, infinity, subnormals, every destination precision and all other arithmetic forms. | Not tested; these finite exact additions do not probe rounding, exceptional values or other opcodes. | UNKNOWN |
| 10 | The executable bytes produced by the encoder actually run, rather than silently recompiling the source. | Probe edits a unique word in its own archive, loads with failOnBinaryArchiveMiss, submits and checks completion. A new process is used for every variant. 576 evaluations, 2304 outputs, no mismatches. | HARDWARE-VERIFIED |
| 11 | The captured-output regression can detect a wrong result. | Flipping bit0 of the M2 Pro literal-00 first output made the test fail; restoring it made the suite pass. | OBSERVED |

The archives, full output words, platform data and checksums are retained under
`Native/crates/agx/tests/hardware/agx2-edits`; its README gives the fresh-capture recipe. These are
correctness results, not throughput, latency, memory or energy measurements. No security setting changed.

## Tooling examples

From `Native/`:

```sh
cargo run --release --bin agxword -- 2a81c0820300
cargo run --release --bin agxword -- 2a81c0820300 B=0x48
cargo run --release --bin agxword -- --assemble FAdd32InstructionDesc 6 \
  Dt=2 S=0 D=0 At=11 Am=0 A=0 Bt=0 Bm=0 B=0x48
```

Both encoding commands produce `2a81c0820001`, the tested +3 form. The reference class, rather than just
its sometimes-ambiguous mnemonic, identifies construction from fields. Do not feed unverified register
or control-flow edits to a live GPU merely because this field encoder accepts them.
