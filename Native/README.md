# Native code research tools

Offline, bounds-checked Rust readers and bounded AGX2 assembly tools. No third-party Rust dependencies
or unsafe Rust. These tools are not wired into Basalt's inference backend and do not execute their input.

```sh
cargo fmt --all --check
cargo clippy --release --all-targets -- -D warnings
cargo test --release
cargo run --release --bin agxdump -- FILE.metalar
cargo run --release --bin anedump -- FILE.hwx
cargo run --release --bin agxword -- 2a81c0820300 B=0x48
cargo run --release --bin agxasm -- kernels/agx2/abs-affine-clip.agx /tmp/clip.bin
```

- `crates/agx`: Metal archive/GPU Mach-O reader, reference-checked AGX2 boundaries/forms, checked
  fixed-length field construction/editing and an exact floating literal codec. Not a complete semantic
  assembler, operand renderer or optimiser. `agxword` inspects/encodes one word; `agxasm` assembles six
  typed float arithmetic forms and splices checked equal-size regions in raw code. Neither executes input.
  `kernels/agx2` has arithmetic-block examples; `kernels/agx2/complete` now authors every executable
  instruction, with a scoped ABI, liveness and exact launch checks. Only the pipeline metadata/container
  envelope remains captured. `kernels/agx2/sized` adds variable bodies, a checked emitter over two pinned
  envelopes and precompiled interface-library loading, without a caller-side MSL source-compile step.
  All three paths retain M1/M2 correctness captures; this is not a general metadata compiler.
- `crates/ane`: captured HWX header, command, segment/section, note and symbol reader. Executable
  payloads remain opaque; not an ANE disassembler.
- `crates/binary`: shared checked byte views and parse errors. AGX's existing public imports are
  re-exported unchanged.

Evidence-classified specifications: `../docs/domain/agx` and `../docs/domain/ane`.
Reproduction scripts: `tools/`; hardware/compiler probes: `../Scripts/probes/`.
See each crate's fixture documentation before interpreting a green run as hardware evidence. The ANE
scalar suite compares retained hardware outputs with an independent integer rounding oracle; fresh
execution is performed only by the explicit capture scripts, not by `cargo test`. The AGX2 hardware
suite likewise checks retained M1/M2 Pro literal/modifier captures; it does not submit GPU work.
