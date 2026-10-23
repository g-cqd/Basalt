# AGX2 instruction-edit hardware captures

Own `Scripts/probes/agx-axpy.metal` source, runtime compiler, `fadd32` originally `2a81c0820300`.
The Rust `agxword` encoder changes only the requested logical fields. The Swift probe finds the exact
word once in the archive, replaces it without growth, and loads with `failOnBinaryArchiveMiss`.
Every variant runs in a new process; no earlier pipeline is created in that process.

- M1: macOS 27.2, 26B5101f, AGX2/g13g.
- M2 Pro: macOS 27.2, 26B5112a, AGX2/g14s.
- 256 literal variants (`B=0...255`), then 32 combinations of `Am=0...3`, `Bm=0...3`, `S=0...1`.
- Four exact binary32 inputs per evaluation: 0, -0.5, 0.25, -100. The preceding FMA has multiplier 0
  and x=0, leaving these inputs for the edited add. All 576 evaluations completed; 2304 output words.
- Outputs agree bit for bit with the independently reference-checked literal expansion, absolute
  value then negation for each source modifier, and optional clamping to [0,1]. This finite domain does
  not establish NaN, infinity, subnormal, rounding, cache-hint, or arbitrary-register semantics.
  Addition of a literal -0 to +0 cannot independently establish the literal's zero sign.
- Archives, complete result arrays, platform data, binary/source hashes and SHA256SUMS are retained.
  These are correctness captures, not performance or energy measurements. No security settings changed.

From `Native/`, in a new output directory:

```sh
cargo build --release --bin agxword
swiftc -O -warnings-as-errors ../Scripts/probes/agx-word-probe.swift -o /tmp/agx-word-probe
python3 tools/capture-agx2-edits.py target/release/agxword /tmp/agx-word-probe /tmp/agx-edits-new
```

The script refuses an existing output directory and a compiler without the known, unique AGX2 word.
It is not an AGX3 probe. `cargo test --release --test agx2_hardware` checks retained captures without a GPU.
