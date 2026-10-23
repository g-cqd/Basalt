# Variable-size bodies and pinned-envelope emission

`xy_a_v2` keeps the validated x/y/a resource and launch ABI, but permits up to 64 instructions/512 body
bytes instead of requiring exactly 46. It does not grant new registers, pointer modes, branches or
resources. The three examples emit 40, 106 and 496 bytes; the last reaches the 64-instruction cap.

From `Native/`, with new output paths:

```sh
cargo build --release --bins
target/release/agxasm pack g14s-26B5112a kernels/agx2/sized/product-chain.agx /tmp/chain.metalar
target/release/agxasm library g14s-26B5112a /tmp/interface.metallib
```

The only supported envelopes are `g13g-26B5101f` (captured M1) and `g14s-26B5112a` (captured M2 Pro).
They are immutable, byte-pinned captures. The emitter does **not** accept or guess at arbitrary archives.
It updates a checked list of section/segment/container sizes, moved offsets, symbol/string-table offsets
and two observed object spans. Unknown metadata otherwise remains byte-for-byte captured, including
compiler resource records and hash bytes. Compiler statistics can be stale for the new body; do not use
them as measurements or as an instruction-count report.

The emitted `.metallib` is a retained precompiled identity/interface carrier and still contains the
original compiler IR. The host probe loads it using `makeLibrary(URL:)`, loads the Rust-emitted archive
and uses `failOnBinaryArchiveMiss`. This path calls neither the MSL source-compile API nor Metal's
add-pipeline/serialize archive-generation APIs. Driver internals have not been traced, so this is not a
claim that no compilation happens anywhere inside the frameworks.

## Explicit eight-word scratch profile

`bilinear-residual.agx` uses `xy_a_v3`: the same pointer/launch contract, but an explicit eight-word
general-register declaration and scratch r3...r7. The emitter changes one observed resource-table
word from 4 to 8 and otherwise preserves the payload. v1/v2 do not gain these registers, and the
legacy raw-entry splice refuses an eight-word requirement even if its body fits in 46 bytes.
The register-budget role is inferred from a controlled compiler corpus; accepted r3...r7 execution
is verified only on the two named builds. See domain/agx 0012 and `tests/resources/README.md`.

Capture this profile separately by appending `scratch` to the command below. Distinct constants in
its r3...r6 variants make their outputs distinguishable; r7 is exercised at all 19 boundary counts.

## Reproduction

On the exact selected part/build, using a fresh output directory:

```sh
swiftc -O -warnings-as-errors ../Scripts/probes/agx-word-probe.swift -o /tmp/agx-sized-probe
python3 tools/capture-agx2-sized.py target/release/agxasm target/release/agxdump \
  /tmp/agx-sized-probe g14s-26B5112a /tmp/agx-sized-new
```

The capture refuses another part/build. It exercises shortened and grown bodies at alignment
boundaries, keeps binding-offset guards, verifies input immutability, and starts a fresh process per
variant. Raw arrays, emitted images, sources, interface libraries and checksums are retained under
`crates/agx/tests/hardware/sized`.

This is partial container ownership, not an independent metadata compiler: general resource declarations,
new interface signatures, general Mach-O/AIR rewriting, AGX3 and ANE executable emission remain open.
No production integration, speed or energy claim follows from these correctness tests.
