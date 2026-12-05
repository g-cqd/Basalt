# Basalt Documentation

Documentation hub for **Basalt** — the Apple Silicon Swift 6 local inference engine, HTTP/MCP server, Apple `FoundationModels` provider, and offline AGX/HWX compiler research workspace.

For exhaustive CLI syntax at any time:

```bash
basalt --help
```

## User Guides

- [Getting Started](getting-started.md) — requirements, building the CLI and library, pulling a model, running your first prompt and server.
- [Recipes](recipes.md) — copy-pasteable commands for common goals: Killer Combo ANE+Metal, Pure ANE (0% GPU), multimodal vision, structured JSON, multi-model serving, cold-SSD prefix caching, and MCP clients.
- [CLI Options](cli-options.md) — every subcommand, flag, default value, and environment variable for `basalt` and `basalt-run`.
- [HTTP & MCP Server](server-and-api.md) — OpenAI (`/v1/*`), Anthropic (`/v1/messages`), Ollama (`/api/*`), utility routes, multi-model profiles (`:fast`, `:thinking`, `:concise`), SSE keep-alive, and MCP tools.
- [Swift SDK & FoundationModels](swift-sdk.md) — embedding Basalt in Swift apps, choosing clean-SDK products, `FoundationModels.LanguageModelSession`, `MetalKeyValueCache`, multimodal APIs, and the fail-closed state/error contract.

## Engine Architecture & Deep Dives

- [Architecture & Products](architecture.md) — plugin-host architecture diagram, product dependency boundaries, private-API isolation, package traits, and companion packages (`Serve/`, `Benchmarks/`, `Native/`).
- [Accelerators](accelerators.md) — Compiled Metal kernels, Full Fused ANE Transformer (`--ane-hybrid` / `--ane`), Splash-style channel-split FFN, AMX/Ozaki-II, BNNS, MPS, and capability probing (ADR-0002).
- [Models, Quantization & Vision](models-and-quantization.md) — supported decoder families (Llama, Qwen 2.5/3/3.5/3.8 MoE, Gemma 2/3/4), every GGUF/MLX/KIVI quantization layout, CLIP/SigLIP multimodal pipelines, and refusal rules.
- [Caching, Speculation & Structured JSON](caching-and-speculation.md) — multi-slot LRU GPU KV pools, cold-SSD `BSKV` + `RHT8` hybrid snapshots, KIVI-4/2, zero-bandwidth SuffixDecoding + canonical-BPE GaaD, cross-model drafting, DFlash 2, and `AemiJSON`-judged `JSONGrammar`.
- [Benchmarks & Verification](benchmarks.md) — M3 verified numbers against `llama.cpp`, paired AB/BA & `compare-loaded` measurement rules, `Scripts/quality.sh`, static analyzers, and fixture verification.

## Engineering Law, Decisions & Research

The files below are governed by the documentation law tested automatically in `Tests/BasaltDocumentationTests/`:

- [Project White Paper](WHITE-PAPER.md) — core principles, measurement rules, private-API confinement, and documentation law (strictly capped at 200 lines).
- [2025–2026 Frontier Research](inference-frontier-2026.md) — arXiv survey mapped to Basalt's implemented kernels and Apple Silicon hardware ceilings.
- [Architecture Decision Records (`docs/adr/`)](adr/) — numbered ADRs (`0001`–`0006`), including [ADR-0002's runtime capability ledger](adr/0002-a-capability-is-bound-to-the-os-build-that-verified-it.md).
- [Roadmaps (`docs/roadmap/`)](roadmap/) — numbered work items (`0001`–`0027`), including [production release readiness (`0026`)](roadmap/0026-production-release-readiness.md) and [Qwen/Gemma architecture coverage (`0027`)](roadmap/0027-qwen-and-gemma-architecture-coverage.md).
- [Engineering Diary (`docs/diary/`)](diary/) — chronological probe and measurement logs (each capped at 256 lines).
- [Hardware Domain Specifications (`docs/domain/`)](domain/) — evidence-classified reverse-engineering specs for Apple GPU (`agx/` `0001`–`0018`) and Apple Neural Engine (`ane/` `0001`–`0011`), every claim carrying a verdict from `{HARDWARE-VERIFIED, OBSERVED, REFERENCE-CHECKED, INFERRED, UNKNOWN}`.

## Repository Pointers

- [`../README.md`](../README.md) — project overview and quick start.
- [`../AGENTS.md`](../AGENTS.md) — contributor/agent commands, gates, and traps.
- [`../CHANGELOG.md`](../CHANGELOG.md) — release and commit history.
- [`../CONTRIBUTING.md`](../CONTRIBUTING.md) · [`../SECURITY.md`](../SECURITY.md) · [`../PRIVACY.md`](../PRIVACY.md) — contribution, security, and privacy policies.
- [`../Native/README.md`](../Native/README.md) — zero-dependency Rust AGX/HWX tools.
