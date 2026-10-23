# Scalar compiler fields and hardware outputs

Two independent datasets; neither is a general ANE instruction decoder.

## Compiler captures

`compiler/{h13g,h14g,h15g}/*.hwx`: seven tiny MIL programs from `programs/`, compiled on the M2 Pro with
ANEC 10.205.4, macOS 27.2 build 26B5112a. Six scalar variants differ only at a field matching their typed
coefficient; scalar 1 is a control that changes the lowering. The field checks are test-only and keyed
to these exact programs/lengths, not a production opcode recogniser.

Reproduce from Native with `tools/capture-ane-scalar-code.sh NEW_DIRECTORY`. Metadata embeds paths;
compare extracted payloads instead of expecting whole-file identity across directories.

## Fresh hardware captures

`hardware/` contains six ordinary-JIT evaluations per machine:

| Directory | Hardware | OS | ANE runtime part |
|---|---|---|---|
| m1-26B5101f | M1 | macOS 27.2, 26B5101f | h13g |
| m2pro-26B5112a | M2 Pro | macOS 27.2, 26B5112a | h14s |
| m3-25G241 | M3 | macOS 26.7.1, 25G241 | h15g |

Every file pair is 4096 little-endian binary16 input/output words (8192 bytes each), shape
[1,64,1,64], row stride 128 bytes. Input words are 0x3000..0x37ff followed by the same magnitudes with the
sign bit set. All products in these six cases are normal. `cases.tsv` supplies literal spellings and
binary16 coefficients; `results.txt` preserves live status and provisional host-cast mismatch counts.
The full output arrays are identical across all three machines.

Reproduce with `tools/capture-ane-scale.sh NEW_DIRECTORY`. This script compiles the standalone probe
against the existing CBasaltANE bridge and executes our own generated models through ordinary JIT.
It does not load an edited HWX, change privileges, or edit a cache. Unique output names prevent source
bundle collisions with another process. Capture success is NOT itself a numerical pass: Rust judges
every returned word independently.

## Oracle and regression

`normal-products.tsv` is 4096 products checked independently with Python struct's binary16 conversion
and exact binary64 midpoint comparisons. `tools/golden_ane_scale.py` reproduces it deterministically.
The Rust integer oracle has two explicit rounding modes and refuses operands/results outside its
normal-number domain. It is a test reference, never used to compute the captured hardware outputs.

The observed multiply kernel agrees bit for bit with nearest-away, including both signs. Nearest-even
differs for 684 inputs for ±3 and four for 1.1. This does not establish a universal ANE rounding mode;
zero/subnormal/nonfinite/overflow behaviour, other kernels and instruction boundaries remain open.

```sh
cargo test --release -p ane --test scale_semantics
(cd crates/ane/tests/scale/compiler && shasum -a 256 -c SHA256SUMS)
for directory in crates/ane/tests/scale/hardware/*; do
  (cd "$directory" && shasum -a 256 -c SHA256SUMS)
done
```

A one-bit hardware-output mutation was caught by the test, then restored. Local ASan/UBSan exercised
capture, actual evaluation, read-back and destruction without findings. Live performance/energy was
not measured.
