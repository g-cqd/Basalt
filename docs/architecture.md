# Architecture & Products

Basalt is designed as a **plugin host**: `BasaltCore` owns only protocols, tensor/architecture descriptors, cache contracts, graph lowering, and the runtime decode loop. Every model format loader, tokenizer, constrained grammar, and hardware backend arrives as an independent SwiftPM product.

## System Architecture

```mermaid
flowchart TD
  CLI["Serve/ · basalt CLI<br/>pull · prompt · embed · info · --serve · --mcp"]
  HTTP["BasaltHTTPRouter (AemiHTTP)<br/>OpenAI /v1/* · Anthropic /v1/messages · Ollama /api/* · /mcp"]
  FM["BasaltFoundationModels<br/>FoundationModels.LanguageModel + Executor"]
  SESS["BasaltEngineSession · BasaltModelRegistry · BatchedDecodeScheduler<br/>Multi-slot LRU KV Pool · SSDPrefixCacheStore (BSKV / RHT8)"]

  CORE["BasaltCore<br/>LanguageModel · VisionEncoder · EmbeddingModel · SpeculativeDecoder<br/>BackendDispatcher · ComputeGraph · KeyValueCache · Sampling"]
  FMT["BasaltFormats<br/>GGUF · MLX Safetensors (AemiJSON)"]
  TXT["BasaltText<br/>ModelTokenizer · ChatTemplate"]
  STR["BasaltStructured<br/>JSONGrammar · RegexGrammar · StringBodyIndex"]

  METAL["BasaltMetal (Public SDK)<br/>Compiled Metal Graph · MSL Kernels · MetalKeyValueCache"]
  ACC["BasaltAccelerate / BasaltMPS (Public SDK)<br/>BNNS · MPSMatrixMultiplication"]
  REF["BasaltBackends<br/>ReferenceBackend (Oracle) · SMEBackend"]
  PRIV["Opt-in Private / Hardware Targets<br/>BasaltANE · BasaltAMX · BasaltMPSGraph · CBasaltMeter"]

  CLI --> HTTP
  CLI --> FM
  HTTP --> SESS
  FM --> CORE
  SESS --> CORE
  SESS --> FMT
  SESS --> STR
  SESS --> METAL
  SESS --> PRIV

  CORE --> METAL
  CORE --> ACC
  CORE --> REF
  CORE --> PRIV
  FMT --> CORE
  TXT --> CORE
  STR --> CORE
```

### Key Architectural Invariants

1. **No upward dependencies:** `BasaltCore` never imports a format loader, tokenizer library, JSON engine, Metal, or any private framework.
2. **One correctness oracle:** `ReferenceBackend` (`BasaltBackends`) is the fixed mathematical oracle. Optimized backends depend on `BasaltBackends` **only in their test targets**, keeping verification independent of shipping code.
3. **Private API is confined, not hidden:** Every private framework or reserved instruction lives in its own opt-in product behind `ComputeBackend` or a dedicated runtime type:
   - `BasaltSilicon` (standalone Apple Silicon accelerator SDK combining `AGX2`/`AGX3` binary-archive disassembly & auditing, native NEON ANE HWX compilation + zero-copy Metal↔ANE `MTLSharedEvent` pipelining, and AMX FP16/BF16/GENLUT Q4 kernels with zero LLM/tokenizer dependencies)
   - `BasaltANE` (`AppleNeuralEngine.framework` via `Abysm`)
   - `BasaltAMX` (AArch64 reserved AMX opcodes, runtime `SIGILL`-probed)
   - `BasaltMPSGraph` (one private KVC key: `MPSGraphCompilationDescriptor.allowedComputeDevices`)
   - `CBasaltMeter` (`libIOReport` energy & DRAM byte counters, measurement only)
4. **Strict Swift 6 everywhere:** Every Swift target compiles with `.swiftLanguageMode(.v6)`, `.strictMemorySafety()`, `ExistentialAny`, `InferIsolatedConformances`, `InternalImportsByDefault`, `MemberImportVisibility`, and `.treatAllWarnings(as: .error)`.

## Product Map (Root Package)

| Product | Responsibility | Private API | External dependencies |
| --- | --- | :---: | --- |
| `BasaltCore` | Protocols, tensor/quant descriptors, `BackendDispatcher`, `ComputeGraph`, `LanguageModel`, `VisionEncoder`, `EmbeddingModel`, KV & recurrent caches, `SSDPrefixCacheStore`, `RHTStateCodec`, `SpeculativeDecoder`, `DFlashSpeculativeDecoder`, `GGUFTokenizer` | No | None (Apple system frameworks only) |
| `BasaltFormats` | Fail-closed GGUF v2/v3 and MLX safetensors loaders | No | `AemiJSONCore` |
| `BasaltText` | Hugging Face / GGUF tokenizers, SentencePiece merge recovery, Jinja chat templates | No | `swift-transformers` (gated by `HuggingFaceTokenizers` trait), `AemiJSONCore` |
| `BasaltStructured` | RFC 8259 JSON Schema byte automaton (`JSONGrammar`), `RegexGrammar`, `StringBodyIndex` | No | `AemiJSONCore`, `AemiKernel`, `AemiRegex` |
| `BasaltBackends` | `ReferenceBackend` oracle and `SMEBackend` probe | No | None |
| `BasaltMetal` | Hand-written Metal kernels (`default.metallib`), compiled prefill/decode/MoE graphs, `MetalKeyValueCache`, chained GPU decode | No | Metal |
| `BasaltAccelerate` | BNNS dense FP16/FP32/mixed CPU backend | No | Accelerate |
| `BasaltMPS` | `MPSMatrixMultiplication` backend | No | MetalPerformanceShaders |
| `BasaltFoundationModels` | Apple `FoundationModels.LanguageModel` + `LanguageModelExecutor` provider | No | FoundationModels |
| `BasaltMPSGraph` | `MPSGraph` with explicit GPU placement | One KVC key | `Abysm` |
| `BasaltAMX` | Apple M1–M3 AMX FP16, native BF16 (`matfp` mode 1), bit-exact INT8 `matint`, fused `genlut` Q4×INT8, and Ozaki-II RNS microkernels | Reserved opcodes | `CBasaltAMX` |
| `BasaltANE` | MIL lowering, native ARM64 NEON HWX compiler (`h14g`/`h15g`), architecture-gated on-disk HWX cache (`ANEHWXCache`), native per-channel INT4 MIL, `ANEGraphBackend`, `ANEFullTransformer` (Killer Combo & Pure ANE), `ChannelSplitANEFFN`, `ANEWatchdogHandoff`, `ANESharedEventPair` | `AppleNeuralEngine` | `Abysm`, `CBasaltANE` |
| `BasaltSilicon` | Standalone Apple Silicon accelerator SDK (zero LLM/tokenizer dependencies): `SiliconCapabilities`, `AGXBinaryArchive` (`AGX2Decoder` 161-descriptor table for M1/M2 + `AGX3Instruction` decoder/auditor/patcher for M3+), `ANEShader` + `MetalANEEventBridge` + `SharedIOSurfaceBuffer`, and `AMXCompute` | `AppleNeuralEngine`, AMX opcodes | `CBasaltANE`, `CBasaltAMX`, Metal |
| `CBasaltMeter` | Hardware energy & DRAM byte counters for benchmarking | `IOReport` | IOKit / CoreFoundation |

### Package Trait: `HuggingFaceTokenizers`

Opt-in (disabled by default) because `huggingface/swift-transformers` currently caps `swift-crypto < 5.0.0`, while `Aemi` requires `swift-crypto >= 5.2.0`. By default, `BasaltText` compiles cleanly on `swift-crypto 5.x` using `BasaltCore.GGUFTokenizer` (`NativeGGUFTokenizer`) + `TokenPieces` + `ChatTemplate`.

## Companion Workspaces

| Directory | Purpose |
| --- | --- |
| `Serve/` | Companion SwiftPM package building `BasaltServer` and the `basalt` CLI binary (`AemiHTTP`, `AemiJSON`, `AemiMCP`). Kept separate so library consumers never pull HTTP/MCP dependencies. |
| `Benchmarks/` | Companion SwiftPM package containing `basalt-run`, `GPURoof`, `BasaltBenchmarks`, and the `Comparison/` paired `llama.cpp` harness. |
| `Native/` | Zero-dependency, zero-`unsafe` Rust workspace (`agx`, `ane`, `binary`) for offline AGX2/AGX3 Metal archive & HWX binary inspection and bounded AGX2 assembly research. See [`Native/README.md`](../Native/README.md). |
| `Scripts/` | Single quality gate (`quality.sh`), static analyzers (`analyzers.sh`), pinned checkpoint fetcher (`fixtures.sh`), test reporter (`run-tests.py`, `test-report.py`), and hardware probes (`Scripts/probes/`). |
