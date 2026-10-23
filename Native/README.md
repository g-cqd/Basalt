# Native code research tools

Offline, bounds-checked Rust readers. No third-party Rust dependencies or unsafe Rust. These tools are
not wired into Basalt's inference backend and do not execute their input.

```sh
cargo fmt --all --check
cargo clippy --release --all-targets -- -D warnings
cargo test --release
cargo run --release --bin agxdump -- FILE.metalar
cargo run --release --bin anedump -- FILE.hwx
```

- `crates/agx`: Metal archive/GPU Mach-O reader and reference-checked AGX2 instruction boundaries/forms.
  Not yet a complete operand renderer, encoder or optimiser.
- `crates/ane`: captured HWX header, command, segment/section, note and symbol reader. Executable
  payloads remain opaque; not an ANE disassembler.
- `crates/binary`: shared checked byte views and parse errors. AGX's existing public imports are
  re-exported unchanged.

Evidence-classified specifications: `../docs/domain/agx` and `../docs/domain/ane`.
Reproduction scripts: `tools/`; hardware/compiler probes: `../Scripts/probes/`.
See each crate's fixture documentation before interpreting a green run as hardware evidence. The ANE
scalar suite compares retained hardware outputs with an independent integer rounding oracle; fresh
execution is performed only by the explicit capture scripts, not by `cargo test`.
