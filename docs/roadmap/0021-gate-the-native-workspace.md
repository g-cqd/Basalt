---
status: done
blocked-by:
date: 2026-10-23
---

# 0021 — Gate the native workspace

`Native/` (Rust) is checked by hand today: `cargo fmt --check`, `cargo clippy --all-targets` with the workspace
lints (pedantic, no `unsafe`, no unchecked arithmetic or indexing outside tests), `cargo test --release`.

## What landed

The three in `Scripts/quality.sh` (formatting fixed in place, verified under `--check`), and therefore in the
pre-push hook and CI. Clippy runs with `-D warnings`.
