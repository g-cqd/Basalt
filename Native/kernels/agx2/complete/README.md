# Complete typed AGX2 bodies: xy_a_v1

Every executable instruction is authored here: grid index, scalar loads, explicit load wait, arithmetic,
store and stop. No compiler-produced instruction bytes are copied into the body. The compiler still
supplies the pipeline metadata/container envelope. This is one verified, narrow ABI, not a general GPU
compiler or a production inference backend.

## ABI and static gates

- M1/M2 AGX2 profile, 46-byte body at text offset 0x40, preceded only by 64 zero padding bytes.
- Buffer x (slot 0) uses uniform pointer u0/u1; y (slot 1) uses u2/u3; float32 scalar a (slot 2) is u6.
- r1 is the unsigned grid-x element index and cannot be read or overwritten by arithmetic. r0=x and
  r2=y load one raw 32-bit value at base + index*4; arithmetic may use only their aliases and u6.
- Both loads must precede `wait_loads`; no pending/discarded/uninitialized source may be read. Half
  aliases are tracked, but discard conservatively invalidates the whole containing 32-bit word until
  finer discard granularity is established. Overlapping discarded sources are refused.
- Only one store, to y[index] from fully live r0, then stop. No instructions after stop, hidden padding,
  new scratch registers, arbitrary pointer arithmetic, branches, shared memory or general barriers.
- Exact 1D dispatch: 1...65536 elements, logical x/y payload lengths exactly 4*N bytes, grid width N.
  Zero counts, byte-count overflow, mismatched buffers and rounded-up grids are refused.

These checks are conditional on this scoped metadata ABI and instruction subset. They do not prove
memory safety for arbitrary raw code, metadata, hardware or scheduling patterns.

## Compile and use

From `Native/`, with new output paths:

```sh
cargo build --release --bins
target/release/agxasm kernel kernels/agx2/complete/abs-affine-clip.agx /tmp/clip-body.bin
target/release/agxasm launch-check kernels/agx2/complete/abs-affine-clip.agx 33 132 132 33
target/release/agxasm kernel-splice compiler.text kernels/agx2/complete/control/axpy.agx \
  kernels/agx2/complete/abs-affine-clip.agx /tmp/complete.text
```

`control/axpy.agx` independently assembles every instruction of the original compiler control. Entry
replacement refuses another compiler layout/preimage and preserves the metadata envelope byte for byte.
The clip example deliberately reverses the two load instructions; the assembler owns their schedule.

Fresh hardware capture (new directory, M1/M2 only):

```sh
swiftc -O -warnings-as-errors ../Scripts/probes/agx-word-probe.swift -o /tmp/agx-complete-probe
python3 tools/capture-agx2-complete.py target/release/agxasm target/release/agxdump \
  target/release/agxword /tmp/agx-complete-probe /tmp/agx-complete-new
```

The probe offsets both bindings into 256-byte head/tail guards, launches exactly N threads, saves complete
post-execution x/y allocations and refuses changed x data or y guards. The capture uses 19 counts around
SIMD/threadgroup boundaries up to 65536, signed zero, clip thresholds, varied signed dyadic data, four
scalar values, fresh processes and archive-miss refusal. All arrays, sources and original/patched
archives are retained under `crates/agx/tests/hardware/complete`.

The `negative` captures are **intentionally invalid**, never supported kernel output: after proving
that the assembler rejects a store to x, the research script changes only that store's buffer field via
the raw word editor, writing three allocated x elements (not out of bounds). Actual GPU execution
changes x, and the live checker fails with retained snapshots. No security setting changes or privilege
escalation are involved. These artifacts must not be used as valid kernel examples.

No throughput/energy benefit is claimed. Metadata ownership, variable-length code and more general
kernels remain roadmap 0022. AGX3 and ANE machine-code authoring remain separate open work.
