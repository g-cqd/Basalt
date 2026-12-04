# Basalt

A local inference engine for Apple silicon in Swift 6, plus an offline Apple GPU (AGX2/AGX3) and Neural Engine (HWX)
binary compiler research workspace in zero-dependency Rust (`Native/`).

Basalt loads transformer checkpoints from **GGUF** and **MLX safetensors** (using `AemiJSON` for strict RFC 8259
JSON parsing and schema validation). Compiled **Metal** is the primary inference acceleration path; **BNNS**
provides a measured dense CPU alternative. MPS, MPSGraph, AMX, and ANE are separate optional providers — not
interchangeable guarantees of model support or precision.

## Quick Start (Library Usage)

Add `Basalt` to your `Package.swift` and link only the products you need (clients that must stay strictly on
public SDK APIs link `BasaltCore`, `BasaltFormats`, `BasaltText`, `BasaltStructured`, `BasaltBackends`, and
`BasaltMetal` / `BasaltAccelerate` / `BasaltMPS`):

```swift
import BasaltBackends
import BasaltCore
import BasaltFormats
import BasaltMetal
import BasaltText

// 1. Load a GGUF or MLX checkpoint locally (no outbound network calls).
let weights = try GGUFFormat().load(at: modelURL)
let tokenizer = try ModelTokenizer.load(from: weights)

// 2. Register compute backends (compiled Metal primary, ReferenceBackend fallback).
var backends: [any ComputeBackend] = []
if case .available(let metal) = MetalBackend.probe(calibration: .unmeasured) {
    backends.append(metal)
}
backends.append(ReferenceBackend())
let dispatcher = BackendDispatcher(backends: backends)

// 3. Build the model and prepare a cache (MetalKeyValueCache for GPU, InMemoryKeyValueCache for host).
let baseModel = try LanguageModel(weights: weights, dispatcher: dispatcher)
let cacheShape = try KeyValueCacheShape(
    architecture: weights.architecture,
    capacity: 2048,
    storage: .none(.float16),
    eviction: .refuse,
    budgetBytes: 256 << 20
)
let cache = try InMemoryKeyValueCache(shape: cacheShape)

// 4. Stream tokens cleanly (reset `cache` before starting a new sequence).
let prompt = tokenizer.encode("Explain Metal threadgroup memory in one sentence.")
let stream = baseModel.stream(
    prompt: prompt,
    options: GenerationOptions(maximumTokens: 128, policy: .greedy),
    cache: cache
)
var outputIDs: [Int] = []
for try await token in stream {
    outputIDs.append(token)
}
print(tokenizer.decode(outputIDs))
```

### State & Error Contract

- **Fail-closed loaders:** Malformed GGUF/Safetensors/MLX offsets, overflowing byte counts, mismatched shard planes,
  or unsupported model features throw typed `EngineError` values instead of trapping or silently approximating.
- **Explicit cache lifecycle:** Starting a new generation on a non-empty cache throws `EngineError.cacheNotEmpty`;
  call `cache.reset()`. Any mid-forward failure (dense or hybrid) quarantines the cache (`cache.isIntact == false`)
  and rejects further inference with `EngineError.cacheStateInvalid` until `cache.reset()`.
- **Optional private backends:** `BasaltANE`, `BasaltAMX`, `BasaltMPSGraph`, and `CBasaltMeter` probe hardware/OS
  availability at runtime and report unavailability explicitly; energy counters report unavailable when hardware
  counters or calibration are missing rather than returning `0`.

## Unified CLI & HTTP/MCP Server (`Serve/`)

Build and run the `basalt` binary from `Serve/` (`swift run --package-path Serve -c release basalt ...`):

```bash
# Pull a GGUF checkpoint from Hugging Face Hub
basalt pull bartowski/SmolLM2-135M-Instruct-GGUF:Q8_0

# Stream a prompt (or schema-constrained JSON / multimodal vision prompt)
basalt --model model.gguf --prompt "Explain Metal threadgroup memory."
basalt --model model.gguf --mmproj mmproj.gguf --image photo.png --prompt "Describe this image."

# Start the OpenAI + Anthropic + Ollama + MCP HTTP/SSE server
basalt --model model.gguf --serve --port 8080 --slots 4 --ssd-cache ~/.cache/basalt-kv
basalt --model-dir /path/to/models --max-models 2 --kv-cache kivi4 --dflash-model dflash.gguf --serve
```

- **HTTP Endpoints**: OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`),
  Anthropic (`/v1/messages`), Ollama (`/api/tags`, `/api/show`, `/api/generate`, `/api/chat`, `/api/embed`),
  `/tokenize`, `/detokenize`, `/health`, and Streamable HTTP `/mcp`.
- **Multimodal Vision-Language**: Load a CLIP/SigLIP `mmproj` GGUF (`--mmproj`) to accept OpenAI `image_url`,
  Anthropic base64 `image` blocks, Ollama `images`, and CLI `--image` inputs (decoded via Apple `ImageIO` /
  `CoreGraphics` and encoded via `VisionEncoder` into `LanguageModel.prefillMultimodalSegments`).
- **Prefix Caching & Speculation**: Multi-slot LRU GPU KV cache (`--slots N`), cold-SSD KV + RHT-INT8 hybrid
  boundary snapshots (`--ssd-cache`), zero-bandwidth `SuffixDrafter` + canonical-BPE GaaD, cross-model
  `--draft-model`, and DFlash 2 block-parallel `--dflash-model`.
- **Full ANE & Killer Combo Accelerators**:
  - `--ane-hybrid` (**The Killer Combo**): Full fused multi-layer Apple Neural Engine prefill (`ANEFullTransformer`,
    zero per-layer CPU sync, direct unified-memory FP16 KV handoff into `MetalKeyValueCache`) paired with
    **Compiled Metal Decode**.
  - `--ane`: Pure Apple Neural Engine end-to-end prefill & `S = 1` decode (0% GPU usage, lowest power).
  - `--ane-prefill` / `--ane-split <0.1..0.9>` / `--ane-chunk <N>`: Per-layer whole-FFN or Splash-style
    channel-split GPU + ANE FFN prefill with `ANEWatchdogHandoff` and automatic greedy prompt chunking.

## Support Matrix

| Model family | Format | Host (`Reference` / `BNNS`) | Compiled `Metal` | Notes |
| --- | --- | --- | --- | --- |
| Llama 3 / TinyLlama / Mistral (dense) | GGUF, MLX | Supported | Supported | RoPE, GQA, YaRN, fp16/Q4_0/Q4_K/Q5_K/Q6_K/Q8_0/IQ4_NL/IQ4_XS/MLX4/8 |
| Qwen 2.5 / Qwen 3 (dense) | GGUF, MLX | Supported | Supported | QK-norm, attention bias, structured JSON decoding (`anyOf`/`oneOf`/`$defs`) |
| Qwen 3.5 dense hybrid (0.8B, 2B, 4B, 9B) | GGUF | Supported | Supported | Gated DeltaNet + full attention (fp32 recurrent state + RHT-INT8 SSD snapshots) |
| Qwen 3.5 / 3.8 MoE (`qwen35moe`, `qwen3_5_moe_text`) | GGUF, MLX | Supported | Supported (stacked 3D) | Compiled GPU `moe_route_topk` + `gather_mm_*` + `moe_combine` + sigmoid-gated shared expert |
| Gemma 2 / Gemma 3 (uniform) | GGUF, MLX | Supported | Supported | Softcap, GeGLU, pre/post norm |
| Gemma 4 (E2B/E4B/12B/31B/26B-A4B) | GGUF, MLX | Supported | Supported (E2B & MoE verified) | Per-layer SWA/global geometry, PLE, KV-shared prefill pruning, tied K/V, compiled GPU routed MoE (`per_expert_scale`) |
| CLIP / SigLIP Vision Projectors (`mmproj`) | GGUF (`clip`) | Supported | Supported | ViT/SigLIP encoder + MLP/linear/spatial-merge/Idefics3 pixel-shuffle projector (verified live on `SmolVLM-256M-Instruct-Q8_0` + `mmproj`) |

## Products

| Product | What it is | Reaches private API |
| --- | --- | --- |
| `BasaltCore` | Protocols, capability model, dispatcher, decode loop, KV & recurrent caches | No |
| `BasaltFormats` | GGUF and MLX safetensors loaders (parsed with `AemiJSON`) | No |
| `BasaltText` | Tokenizers and chat templates (`swift-transformers`, `swift-jinja`, `AemiJSON`) | No |
| `BasaltStructured` | Constrained decoding to a JSON Schema (read and judged by `AemiJSON`) | No |
| `BasaltBackends` | Reference backend every other backend is judged against | No |
| `BasaltMetal` | Hand-written Metal kernels and compiled decode/prefill regions | No |
| `BasaltMPS` | `MPSMatrixMultiplication` | No |
| `BasaltMPSGraph` | MPSGraph, with optional device placement | One key |
| `BasaltAccelerate` | BNNS dense CPU provider | No |
| `BasaltAMX` | AMX coprocessor microkernel (M1–M3, runtime `SIGILL`-probed) | Reserved instructions |
| `BasaltANE` | Compiled MIL regions on the Apple Neural Engine | `AppleNeuralEngine` |
| `CBasaltMeter` | Energy and DRAM counters, for measurement only | `IOReport` |

## Native GPU & ANE Research Workspace (`Native/`)

Offline, zero-dependency, zero-`unsafe` Rust readers and bounded assemblers (`agxdump`, `agxword`, `agxasm`,
`anedump`, `anepack`) alongside 23 evidence-classified specifications in `docs/domain/agx/` and `docs/domain/ane/`.
See [`Native/README.md`](Native/README.md) for commands and hardware evidence boundaries.

## Requirements & Quality Gate

- **Platform:** Apple silicon, macOS 27+, Swift 6.4+ (verified on M1, M2 Pro, and M3 / macOS 27.2.1 / Swift 6.4.2).
- **Single gate:** `Scripts/quality.sh` (Swift formatting, SwiftLint metrics, `deadwood`/`dolly`/`arcleak`, release tests).
- **Docs & roadmaps:** See [`AGENTS.md`](AGENTS.md), [`docs/WHITE-PAPER.md`](docs/WHITE-PAPER.md),
  [production release checklist (`0026`)](docs/roadmap/0026-production-release-readiness.md), and
  [Qwen/Gemma architecture roadmap (`0027`)](docs/roadmap/0027-qwen-and-gemma-architecture-coverage.md).
- **Security & privacy:** See [`SECURITY.md`](SECURITY.md) and [`PRIVACY.md`](PRIVACY.md).
