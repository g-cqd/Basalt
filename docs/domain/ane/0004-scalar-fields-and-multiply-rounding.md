---
status: draft
verified-on: ANEC 10.205.4 (26B5112a), h13g/h14g/h15g offline captures; JIT execution on M1 (26B5101f), M2 Pro (26B5112a), M3 (25G241)
---

# 0004 Scalar fields and multiply rounding

Two distinct experiments: controlled compiler-output differences, and hardware evaluation through the
ordinary JIT API. We have not captured the JIT path's actual executable bytes, nor executed a patched HWX.
A compiler field is not yet a decoded instruction operand.

## Controlled scalar fields

Source: `Native/crates/ane/tests/scale/programs`. Same `[1,64,1,64]` fp16 input/output, one typed fp16
scalar constant and one multiply. The compiler capture script builds seven variants for three targets.

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | Changing only the scalar among 3, 3.1, 1.1, 1.0005, -3.1 and -3 changes only one contiguous field in the executable section, for each of the three targets. | 18 compiler captures; tests compare the complete text prefix and suffix outside the field, not merely the differing byte. | OBSERVED |
| 2 | h13g's field is two bytes at text-relative 0x1b6 in a 504-byte text section; h14g's is two bytes at 0x9a in 196 bytes. Both match little-endian binary16. | Typed constants encode 0x4200, 0x4233, 0x3c66, 0x3c01, 0xc233 and 0xc200, respectively; `scale_semantics.rs`. | OBSERVED |
| 3 | h15g's field is four bytes at text-relative 0x98 in 232 bytes and matches binary32 expansion of the already-rounded binary16 coefficient. | 3 encodes 0x40400000; 3.1 encodes 0x40466000 (3.099609375), not unrounded binary32 3.1. The six variants agree with exact normal-half expansion. | OBSERVED |
| 4 | These offsets identify an operand in arbitrary programs of the same CPU subtype or text length. | The scalar-1 control changes the lowering: h14g/h15g text lengths change, and h13g retains length 504 but changes many other bytes. Instruction boundaries/configuration boundaries remain undecoded. | UNKNOWN |
| 5 | The field is the multiplier consumed by the hardware, and editing it changes the result. | Strong compiler differential evidence associates the field with the source constant, but an edited program has not run. | INFERRED |
| 6 | The compiler's literal-conversion tie rule, including subnormal/overflow/NaN behaviour. | These six finite normal values do not establish every conversion boundary. No such general rule is adopted. | UNKNOWN |

All offsets above are observations for these source programs and compiler version, not a public
`ScalarInstruction` schema. The Rust code that checks them lives with the fixtures, not in the decoder.

## Hardware arithmetic, through ordinary JIT

Probe: `Scripts/probes/ane-scale-semantics.m`, built against the existing CBasaltANE bridge.
It creates unique source-bundle identities, compiles/loads normally, writes 4096 halfwords, evaluates,
reads all 4096 outputs and destroys the model. It changes no system setting and uses no precompiled route.

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 7 | The six tested scalar kernels produce identical complete output arrays on M1, M2 Pro and M3. | Fresh captures under `tests/scale/hardware`, all three OS builds recorded; byte-for-byte comparisons across machines. 18 evaluations, 73,728 outputs. | HARDWARE-VERIFIED |
| 8 | On this domain, the products equal nearest rounding with halfway cases away from zero, after coefficient conversion to binary16. | Every output agrees bit for bit with an integer-only exact-significand oracle. Inputs are positive normal binary16 values 0x3000–0x37ff and their negative counterparts. All tested products are normal. | HARDWARE-VERIFIED |
| 9 | Ties-to-even differs observably, not just in a tolerance choice. | Multiplication by 3 or -3 disagrees at 684/4096 inputs per machine; 1.1 at 4/4096. The other three coefficients have no ties-to-even disagreements in this grid. | HARDWARE-VERIFIED |
| 10 | A specific tie rounds away for both signs. | `0x3003 × 0x4200`: exact 0.3760986328125; hardware 0x3605 versus ties-to-even 0x3604. Negative input produces 0xb605 versus 0xb604. All three machines agree. | HARDWARE-VERIFIED |
| 11 | Nearest-away is the rule for all ANE arithmetic, all input ranges, all kernels and OS builds. | Not tested. The multiplier configuration, conversion stage, or another part of this lowering may select the rule. Zero, subnormals, infinities, NaNs and overflow are outside this capture grid. | UNKNOWN |
| 12 | These hardware results identify the captured offline field's instruction semantics. | The same source operation runs, but its JIT executable is not captured; opcode boundaries and the connection to the offline field remain unresolved. | UNKNOWN |
| 13 | The integer oracle itself is independently checked. | 4096 normal products compared with Python struct's ties-to-even conversion and an exact binary64 midpoint check for nearest-away; the Rust oracle refuses unsupported domains rather than approximating. | REFERENCE-CHECKED |
| 14 | The regression detects a wrong hardware output. | Flipping one bit in the retained M2 Pro three-multiply output made the test fail at input 0x3000; restoring the capture made it pass. ASan/UBSan also exercised the live local capture/evaluate/read path without findings. | OBSERVED |

This is a scoped arithmetic observation, not a change to the frozen host model oracle or to any backend
tolerance. No speed or energy conclusion follows.

## Reproduction

From `Native/`, with new output directories:

```sh
tools/capture-ane-scalar-code.sh /tmp/ane-scalar-code-new
tools/capture-ane-scale.sh /tmp/ane-hardware-new
python3 tools/golden_ane_scale.py > /tmp/ane-normal-products.tsv
cargo test --release -p ane --test scale_semantics
```

The last command checks retained captures; the hardware capture script is what performs a fresh evaluation.
See `crates/ane/tests/scale/README.md` for provenance, domains and integrity checks.
