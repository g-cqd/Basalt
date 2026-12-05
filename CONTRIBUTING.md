# Contributing to Basalt

Thank you for your interest in contributing to Basalt. Read [`docs/WHITE-PAPER.md`](docs/WHITE-PAPER.md) and [`AGENTS.md`](AGENTS.md) before opening a pull request.

## Reporting Issues

- For bugs and feature requests, open an issue on [GitHub](https://github.com/g-cqd/Basalt/issues) with a minimal reproduction, macOS version and build (e.g. `sw_vers`), Apple Silicon generation, and Swift toolchain version.
- For security vulnerabilities (including parser crashes, integer overflows, or out-of-bounds reads on untrusted GGUF, Safetensors, MLX, or image inputs), **do not** open a public issue — follow [`SECURITY.md`](SECURITY.md).

## Pull Requests

1. **Keep changes small and verified in Release mode.** Add focused Swift Testing unit tests (or `cargo test --release` for `Native/`).
2. **Run the single quality gate:**
   ```bash
   Scripts/quality.sh --check
   ```
   This runs `swift-format --strict`, `swiftlint --strict`, `TODO`/`FIXME` checks, `deadwood`/`dolly`/`arcleak`, Python harness tests, Rust `Native/` (`rustfmt`, `clippy -D warnings`, `cargo test --release`), `Benchmarks` release build, `Serve` release tests, and all 12 root release test targets.
3. **Respect the documentation law** enforced by `BasaltDocumentationTests`:
   - `docs/WHITE-PAPER.md` stays ≤ 200 lines.
   - `docs/diary/YYYY-MM-DD-NN.md` files stay ≤ 256 lines.
   - `docs/adr/` and `docs/roadmap/` are numbered without gaps and carry valid front matter.
   - `docs/domain/` specifications carry `status:`, `verified-on:`, and `Claim / Evidence / Verdict` tables with verdicts from the closed vocabulary.
4. **Never edit `.swift-format` or `.swiftlint.yml` directly** — they are Aemi's canonical files.
5. **Respect private-API confinement and ADR-0002:** `BasaltCore`, `BasaltFormats`, `BasaltText`, `BasaltStructured`, `BasaltBackends`, `BasaltMetal`, `BasaltAccelerate`, `BasaltMPS`, and `BasaltFoundationModels` must never import private frameworks. Every new private or hardware capability requires a runtime probe, a test, and a row in [ADR-0002](docs/adr/0002-a-capability-is-bound-to-the-os-build-that-verified-it.md).
6. **Maintain strict Swift 6 & memory safety:** zero warnings, no force unwraps, no `try!`, and explicit `unsafe` annotations under `StrictMemorySafety`.
