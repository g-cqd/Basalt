# Focused AGX2 arithmetic blocks

**Complete kernel bodies are now available in [`complete/`](complete/README.md)**: typed index,
loads/wait, arithmetic, store/stop plus ABI/liveness and guarded-launch checks. Only their metadata
container envelope still comes from the compiler. The original arithmetic-only examples below remain
as the earlier, independently captured bootstrap path. [`sized/`](sized/README.md) now removes the fixed
body budget using checked emission from two pinned envelopes and a retained precompiled interface
library; unknown metadata semantics are still not claimed.

These are real, typed assembly sources, not decimal constants substituted into compiler output:

- `abs-affine-clip.agx`: `clamp(0.5 * (a * abs(x) - y), 0, 1)`.
- `product-affine.agx`: `a * (x * y) - 1.5` (the final step is fused).

They replace **all 14 bytes of arithmetic** in the owned `agx-axpy.metal` probe. The compiler still owns
thread-index calculation, loads/stores, wait, buffer/uniform bindings and pipeline metadata. The scoped
ABI is r0=x, r2=y, u6=a after the load wait; output r0 feeds the existing store. This is a bootstrap route
to direct kernel authoring, not a standalone GPU executable generator or production inference backend.

The caller explicitly allocates registers and lifetime hints. `.long` fixes the instruction budget;
there is no hidden padding, allocation, hazard scheduling or relocation. The splice gate refuses
wrong preimages, growth, noninstruction boundaries and replacement of nonarithmetic instructions.
Never change memory bindings, scratch registers or liveness on an argument alone.

## Use

From `Native/`:

```sh
cargo build --release --bins
target/release/agxasm kernels/agx2/abs-affine-clip.agx /tmp/abs-affine-clip.bin
# Or splice into an extracted AGX2 code buffer, retaining the original bytes as a precondition:
target/release/agxasm splice shell.text 0x56 expected.bin \
  kernels/agx2/abs-affine-clip.agx /tmp/new.text
```

Only six canonical fp16/fp32 add/multiply/FMA forms are supported, with optional `.sat` and `.long`.
General/uniform registers spell `rN`/`uN`, half registers `rNl`/`rNh`/`uNl`/`uNh`. Source modifiers are
`.abs` then `.neg`, plus at most one `.cache`/`.discard` hint; destinations permit `.cache`. Literals
are exact plain decimals: no scientific/hex notation and **no rounding to a nearby encodable value**.
For example, `1.000000001` is refused rather than silently becoming 1.0 through a host float parser.

Fresh hardware capture (M1/M2 only; script refuses existing output):

```sh
swiftc -O -warnings-as-errors ../Scripts/probes/agx-word-probe.swift -o /tmp/agx-kernel-probe
python3 tools/capture-agx2-kernels.py target/release/agxasm target/release/agxdump \
  /tmp/agx-kernel-probe /tmp/agx-kernels-new
```

Each variant runs in a new process with `failOnBinaryArchiveMiss`, using thousands of exact dyadic
inputs and a separately checked source-kernel control. Retained M1/M2 captures live in
`crates/agx/tests/hardware/handwritten`. These are correctness experiments, not performance results.
M3/AGX3 has a different ISA and is refused by this live probe. ANE instruction authoring remains separate
research: no edited ANE executable has run through the currently established routes.
