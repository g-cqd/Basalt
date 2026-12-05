# Changelog

All notable changes to `Basalt` are documented here.

## Unreleased

### `BasaltSilicon` SDK, Native NEON ANE HWX Compiler & AMX Extended ISA
- Added standalone `BasaltSilicon` product (zero LLM/tokenizer dependencies): `SiliconCapabilities`, `AGXBinaryArchive` (`AGX2Decoder` 161-descriptor table + `AGX3Instruction` decoder/auditor/patcher), `ANEShader`, `MetalANEEventBridge` / `SharedIOSurfaceBuffer`, and `AMXCompute`.
- Added native ARM64 NEON ANE HWX compiler (`CBasaltANEHWX.c`, `ANENativeCompiler`) supporting FP16/INT8/INT4 + LUT activations (`h14g`/`h15g`, up to **6.03 TOPS** on M3), architecture-gated on-disk HWX cache (`ANEHWXCache`, **5.7×–9.7×** warm speedup), and native per-channel INT4 MIL (`constexpr_blockwise_shift_scale`).
- Added AMX BF16 (`matfp` mode 1) and fused `genlut` Q4×INT8 microkernels (`CBasaltAMXExtended.c`), plus hardware specs `docs/domain/agx/0018` and `docs/domain/ane/0011`.
- Made `HuggingFaceTokenizers` an opt-in package trait so `Basalt` resolves cleanly on `swift-crypto 5.2+` across the `Aemi` family (`NativeGGUFTokenizer`).

### Full Fused ANE Transformer Engine & Accelerators
- Added **Full Fused Multi-Layer ANE Transformer Engine** (`ANEFullTransformerProgram`, `ANEFullTransformer`) compiling entire multi-layer transformer stages (RMSNorm, FP16 or per-channel INT8 `constexpr_affine_dequantize` Q/K/V/O convs, optional QK-norm, grouped-conv RoPE, full multi-head GQA causal attention over static KV capacity `C`, SwiGLU/GeGLU FFN, final RMSNorm) into 1–3 fused ANE procedures (<176 MiB/stage, zero per-layer CPU round-trips).
- Added **The Killer Combo (`--ane-hybrid`)**: auto-chunked fused ANE prefill with direct channel-major FP16 KV scatter (`ChannelMajorFP16KeyValueSink`) into `MetalKeyValueCache` followed by compiled Metal decode (up to **6,397 t/s** prefill / **333.4 t/s** decode on Apple M3).
- Added **Pure ANE End-to-End (`--ane`)**: fused ANE prefill + `S = 1` ANE decode with **0% GPU utilization** (up to **6,437 t/s** prefill on SmolLM2-135M, **2,031 t/s** prefill on Qwen3-0.6B).
- Added Splash-style channel-split GPU + ANE FFN prefill (`ChannelSplitANEFFN`, `--ane-split`), `ANEWatchdogHandoff`, and greedy prompt auto-chunking (`--ane-prefill`, `--ane-chunk`).
- Removed experimental `MultiplexedComputeBackend` and `ANEMatrixLane` in favor of `ANEFullTransformer` and `ChannelSplitANEFFN`.
- Added hardware Metal↔ANE `_ANESharedEvents` synchronization (`ANESharedEventPair`) and adopted `Abysm` for Objective-C private runtime bridges.

### Compiled Metal Kernels & MoE
- Added **Compiled Metal MoE graph lowering** (`GatherMM.metal`: `moe_route_topk`, `gather_mm_{f32,f16,q4_0,q8_0,q4_K,q5_K,q6_K}`, `moe_combine`) supporting both Qwen 3.5/3.8 MoE (sigmoid-gated shared expert) and Gemma 4 MoE (`per_expert_scale`, parallel dense FFN).
- Added `SkinnyGEMV.metal` hardware `simdgroup_matrix` MMA (`BM=8, BN=16`) for multi-token speculative verification and batched decode, plus packed `Q5_K` GEMM in `PackedGEMM.metal`.
- Added native `IQ4_NL` and `IQ4_XS` Metal GEMV/dequant kernels, `AttentionKIVI.metal` GPU KIVI-4/KIVI-2 KV caches (`--kv-cache`), Flash-Decoding split-K, `metalSPARSE 2:4`, and `DropKS` 1-level Strassen-Winograd with `<bos>` row peeling.
- Verified Gemma 4 E2B compiled Metal decode & KV-shared prefill pruning alongside Qwen 3.5 hybrid Gated DeltaNet checkpoints.

### Multimodal Vision-Language, Prefix Caching & Speculation
- Implemented end-to-end **Multimodal Vision-Language** support: CLIP/SigLIP `mmproj` GGUF loader (`VisionConfiguration`, `VisionEncoder`, Idefics3 pixel-shuffle), Apple `ImageIO`/`CoreGraphics` `ImageLoader`, `LanguageModel+Multimodal`, CLI `--mmproj`/`--image`, OpenAI `image_url`, Anthropic `image`, and Ollama `images` (verified live on `SmolVLM-256M-Instruct-Q8_0` + `mmproj`).
- Added multi-slot LRU GPU KV prefix-cache pool (`--slots N`) and cold-SSD `BSKV` v1 prefix snapshots (`--ssd-cache`) with `RHTStateCodec` (`RHT8` Hadamard+INT8) hybrid GDN boundary snapshots (verified live on `Qwen3.5-4B-Q4_K_M`).
- Added zero-bandwidth `SuffixDrafter` + canonical-BPE `GrammarDrafter` (GaaD), cross-model `--draft-model`, `DFlashSpeculativeDecoder` (`--dflash-model`), and `BatchedDecodeScheduler`.
- Completed Roadmaps `0013` (`StringBodyIndex`, 1 ms cold / 0.077 ms cached 128k-vocab string masks) and `0014` (`JSONGrammar` optional properties, `anyOf`/`oneOf`, type arrays, and local `$defs`/`$ref`).

### Unified CLI, HTTP/MCP Server & Apple `FoundationModels`
- Added `BasaltFoundationModels` (`FoundationModels.LanguageModel` + `LanguageModelExecutor`) with `@Generable` guided generation, `Tool` calling, streaming `Transcript`s, and `RadixPrefixCache` prefix reuse.
- Built the unified `basalt` CLI & `BasaltServer` (`Serve/`, built on `AemiHTTP`, `AemiJSON`, `AemiMCP`): `basalt pull`, OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`), Anthropic (`/v1/messages`), Ollama (`/api/*`), `/tokenize`, `/detokenize`, `/health`, SSE keep-alive, `BasaltModelRegistry` (`--model-dir`, built-in `:fast`/`:thinking`/`:concise` profiles), and Streamable HTTP + stdio MCP (`/mcp`, `--mcp`).

### Documentation & Repository Foundations
- Added complete user & architecture documentation under `docs/` (`README.md`, `getting-started.md`, `recipes.md`, `cli-options.md`, `server-and-api.md`, `swift-sdk.md`, `architecture.md`, `accelerators.md`, `models-and-quantization.md`, `caching-and-speculation.md`, `benchmarks.md`).
- Extracted `Basalt` into standalone public repository `g-cqd/Basalt` (preserving 336 commits from `RP/basalt`), migrated JSON parsing to `AemiJSON`, added Apple9+ (M3) GEMV occupancy pins, and added `LICENSE`, `SECURITY.md`, `PRIVACY.md`, and `CONTRIBUTING.md`.
