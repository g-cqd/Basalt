---
status: pending
blocked-by:
date: 2026-10-22
---

# 0008 — Fetch the rest of the fixtures

`Scripts/fixtures.sh` fetches and verifies the `core` tier: eight GGUF checkpoints whose sizes and SHA-256
match the ones `Benchmarks/Comparison/results/measurement.json` recorded, so the files are the bytes that
run was measured on. With them present the suite runs 943 of 992 tests; `Scripts/test-report.py` names the
49 that still cancel.

## What is left

Checkpoints read by one suite each, not yet in the manifest because their provenance is not recorded:

- an MLX Llama 3.2 3B 4-bit snapshot in the Hugging Face cache, and `mlx-qwen` (285 MB, MLX 4-bit g64);
- TinyLlama 1.1B Chat Q4_K_M and Q2_K, Gemma 2B Q4_K_M, a Gemma 4 E4B IQ2_M;
- Qwen2.5-1.5B Instruct Q4_K_M and OLMo 2 1B Instruct Q4_K_M;
- the tokenizer references under `reference/`.

For each: find the file whose hash the suites' expectations were written against (a differently built file
changes greedy tokens and the llama.cpp agreement tests would disagree for a reason that is not the engine),
pin it in `Scripts/fixtures.manifest`, and fetch it.

`mlx-qwen` is now present, fetched with `huggingface_hub` from `mlx-community/Qwen2.5-0.5B-Instruct-4bit`
(278 MB of weights) and not yet in the manifest, which pins single files by SHA-256. A directory entry, with each
file pinned, is part of this.

