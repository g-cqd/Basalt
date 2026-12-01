# Contributing to Basalt

Thank you for your interest in contributing to `Basalt`!

## Reporting Issues

- For bugs and feature requests, open an issue on [GitHub](https://github.com/g-cqd/Basalt/issues) with a
  minimal reproduction, macOS version, Apple Silicon generation, and Swift toolchain version.
- For security vulnerabilities (including parser crashes or out-of-bounds reads on untrusted GGUF,
  Safetensors, or MLX checkpoints), **do not** open a public issue — follow [`SECURITY.md`](SECURITY.md).

## Pull Requests

1. Keep increments small and covered by Swift Testing unit tests (or `cargo test --release` for `Native/`).
2. Run `swift test -c release`, `swift-format` with `.swift-format`, and `cargo clippy --release --all-targets -- -D warnings` (in `Native/`).
3. Respect the documentation law enforced by `BasaltDocumentationTests` (`docs/WHITE-PAPER.md`, `docs/adr/`,
   `docs/roadmap/`, `docs/diary/`, `docs/domain/`).
4. Ensure strict Swift 6 concurrency and `StrictMemorySafety` checks pass with zero warnings.
