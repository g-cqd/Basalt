# Basalt

**A local LLM & Vision-Language inference engine for Apple Silicon in Swift 6** — with hand-written Metal kernels, a full fused Apple Neural Engine transformer engine, Apple `FoundationModels` integration, a unified OpenAI/Anthropic/Ollama/MCP server, and an offline zero-`unsafe` Rust AGX/HWX compiler research workspace.

```bash
# 1. Pull a quantized GGUF model from Hugging Face Hub
basalt pull bartowski/SmolLM2-135M-Instruct-GGUF:Q8_0

# 2. Stream a prompt — or offload prefill to ANE and decode on compiled Metal
basalt --model ~/.cache/basalt/models/bartowski_SmolLM2-135M-Instruct-GGUF_SmolLM2-135M-Instruct-Q8_0.gguf \
       --ane-hybrid --prompt "Explain unified memory on Apple Silicon in two sentences."

# 3. Serve OpenAI, Anthropic, Ollama & MCP endpoints with prefix caching
basalt --model model.gguf --serve --port 8080 --slots 4 --ssd-cache ~/.cache/basalt-kv
```

## Highlights

- **Compiled Metal decode & prefill:** Hand-written MSL kernels (`Quantised.metal`, `PackedGEMM.metal`, `SkinnyGEMV.metal`, `Flash.metal`, `FlashDecode.metal`, `HybridChunked.metal`, `GatherMM.metal`) running native `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `MLX4/8`, and `fp16` with fused RMSNorm + bias + SwiGLU/GeGLU epilogues, chained GPU argmax, and compiled MoE routing.
- **Standalone Apple Silicon Accelerator SDK (`BasaltSilicon`):** Zero-LLM-dependency SwiftPM product exposing live hardware capability probing (`SiliconCapabilities`), **AGX2** (161-descriptor M1/M2 decoder/auditor) & **AGX3** (M3+ HMMA/RT/SIMD decoder, auditor & checked binary-archive patcher), **ARM64 NEON native ANE HWX compilation** (`h14g`/`h15g`, `0.13 ms` compile, up to **6.03 TOPS** INT4), zero-copy **Metal ↔ ANE `IOSurface` + `MTLSharedEvent`** pipelining, and **AMX FP16/BF16/GENLUT Q4** kernels for game engines and custom compute shaders.
- **Full fused ANE & The Killer Combo:** `--ane-hybrid` compiles entire multi-layer transformer blocks into 1–3 fused Apple Neural Engine procedures (`ANEFullTransformer`, zero per-layer CPU round-trips, native per-channel INT4 on Q4 checkpoints, architecture-gated on-disk HWX cache for **5.7×–9.7×** faster warm reload on M2/M3), scatters channel-major FP16 KV directly into unified-memory `MetalKeyValueCache`, and hands off to compiled Metal decode. `--ane` runs both prefill and decode 100% on ANE (**0% GPU**).
- **Drop-in Apple `FoundationModels` provider:** `BasaltFoundationModels` exposes any local GGUF model through Apple's `FoundationModels.LanguageModel` & `LanguageModelSession` — including `@Generable` schema-constrained generation, `Tool` calling, streaming `Transcript`s, and automatic KV prefix reuse.
- **One server, four protocols:** `basalt --serve` (built on `AemiHTTP`, `AemiJSON`, and `AemiMCP`) speaks **OpenAI** (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`), **Anthropic** (`/v1/messages`), **Ollama** (`/api/*`), and **MCP** (`/mcp` Streamable HTTP & `--mcp` stdio).
- **Multimodal Vision-Language & 2026 inference stack:** CLIP/SigLIP `mmproj` vision encoding (`--mmproj`, `--image`, OpenAI `image_url`, Anthropic `image`, Ollama `images`), KIVI-4/2 quantized KV caches (`--kv-cache`), multi-slot LRU GPU + cold-SSD `BSKV` / `RHT8` hybrid prefix caches (`--slots`, `--ssd-cache`), zero-bandwidth `SuffixDrafter` + canonical-BPE Grammar-as-a-Drafter (`--schema`), cross-model `--draft-model`, and DFlash 2 block-parallel `--dflash-model`.
- **Fail-closed correctness & isolated private APIs:** Every backend is verified against one oracle (`ReferenceBackend`). Private frameworks (`AppleNeuralEngine`, AMX reserved opcodes, `IOReport`, one `MPSGraph` key) are isolated into opt-in targets; `BasaltCore` and `BasaltMetal` link only public Apple SDK frameworks.

## Verified Performance (Apple M3, 10-core GPU / 16-core ANE / 100 GB/s)

Measured on ~800-token prompts and 64 greedy decode tokens with **exact bit-for-bit greedy token parity** against `llama.cpp` (`llama-bench`):

| Model | Mode | Prefill (`t/s`) | Decode (`t/s`) | Notes |
| --- | --- | ---: | ---: | --- |
| `SmolLM2-135M f16` | Basalt Metal compiled | **8,541** | **249.4** | `1.01×` pp / `1.29×` tg vs `llama.cpp` (`8,484` / `193.0`) |
| | Basalt `--ane-hybrid` (Killer Combo) | **6,397** | **229.8** | Fused ANE prefill → compiled Metal decode |
| | Basalt `--ane` (Pure ANE) | **6,437** | **104.6** | **0% GPU** end-to-end |
| `SmolLM2-135M Q8_0` | Basalt Metal compiled | **7,861** | **401.7** | `0.96×` pp / `1.77×` tg vs `llama.cpp` (`8,154` / `226.8`) |
| | Basalt `--ane-hybrid` (Killer Combo) | **5,898** | **333.4** | INT8 ANE prefill → compiled Metal decode |
| `Qwen3-0.6B Q8_0` | Basalt Metal compiled | **2,183** | **116.0** | `0.96×` pp / `1.16×` tg vs `llama.cpp` (`2,267` / `99.6`) |
| | Basalt `--ane` (Pure ANE) | **2,031** | **40.4** | 379 ms TTFT, **0% GPU**, immune to GPU contention |
| `Gemma-4-E2B Q4_0` | Basalt Metal compiled | **1,533** | **43.2** | Per-layer SWA/global, PLE, KV-shared prefill pruning |
| `Qwen3.5-4B Q4_K_M` | Basalt Metal compiled | **250.2** | **25.0** | `1.07×` pp / `1.15×` tg vs `llama.cpp` (`233.0` / `21.8`); hybrid GDN |

See [`docs/benchmarks.md`](docs/benchmarks.md) for the full methodology, hardware ceilings, and paired benchmark protocol.

## Install & Run

Requires Apple Silicon, **macOS 27+**, and **Swift 6.4+**.

```bash
git clone https://github.com/g-cqd/Basalt.git && cd Basalt

# Build the unified CLI + HTTP/MCP server (Release)
swift build --package-path Serve -c release
cp Serve/.build/release/basalt /usr/local/bin/
```

### Everyday CLI commands

```bash
basalt pull bartowski/SmolLM2-135M-Instruct-GGUF:Q8_0
basalt --model model.gguf --info
basalt --model model.gguf --prompt "Summarize Swift 6 strict memory safety."
basalt --model model.gguf --prompt "Return a JSON object" --schema schema.json
basalt --model model.gguf --mmproj mmproj.gguf --image photo.png --prompt "What is in this photo?"
basalt --model model.gguf --embed "Apple Silicon unified memory"
basalt --model-dir ~/Models --max-models 2 --kv-cache kivi4 --slots 4 --ssd-cache ~/.cache/basalt-kv --serve
basalt --model model.gguf --mcp
```

See [`docs/cli-options.md`](docs/cli-options.md) and [`docs/recipes.md`](docs/recipes.md) for all flags and task-oriented workflows.

## Use as a Swift Library

Add `Basalt` to `Package.swift` and link only the products you need:

```swift
import BasaltBackends
import BasaltCore
import BasaltFormats
import BasaltMetal
import BasaltText

let weights = try GGUFFormat().load(at: modelURL)
let tokenizer = try ModelTokenizer.load(from: weights)

var backends: [any ComputeBackend] = []
if case .available(let metal) = MetalBackend.probe(calibration: .unmeasured) {
    backends.append(metal)
}
backends.append(ReferenceBackend())

let model = try LanguageModel(weights: weights, dispatcher: BackendDispatcher(backends: backends))
let shape = try KeyValueCacheShape(
    architecture: weights.architecture,
    capacity: 2048,
    storage: .none(.float16),
    eviction: .refuse,
    budgetBytes: 256 << 20
)
let cache = try InMemoryKeyValueCache(shape: shape)

for try await token in model.stream(
    prompt: tokenizer.encode("Explain Metal threadgroup memory in one sentence."),
    options: GenerationOptions(maximumTokens: 128, policy: .greedy),
    cache: cache
) {
    print(tokenizer.decode([token]), terminator: "")
}
```

Or run any GGUF model directly through Apple's **`FoundationModels`** framework (`BasaltFoundationModels`):

```swift
import BasaltFoundationModels
import FoundationModels

let session = LanguageModelSession(model: BasaltLanguageModel(path: "/path/to/model.gguf"))
let reply = try await session.respond(to: "Name three properties of unified memory.")
```

### Embedding Basalt In-Process (`BasaltEngine`)

For macOS apps that want in-process streaming, prefix caching, header-only metadata inspection, and Hugging Face GGUF downloads without running `basalt --serve`, depend on the root **`BasaltEngine`** library product:

```swift
import BasaltEngine

// 1. Inspect GGUF metadata + memory estimate without loading weights or compiling Metal
let info = try ModelInfo.read(url: modelURL)
let mem = info.estimatedMemory(contextCapacity: 8192, slotCount: 2)

// 2. Load with progress phases, stream UTF-8-safe deltas, and unload deterministically
let session = try await BasaltEngineSession(
    modelURL: modelURL, contextCapacity: 8192, slotCount: 2, acceleratorMode: .metal,
    progress: { phase in print(phase.fractionCompleted, phase) })

for try await event in session.stream(ChatGenerationRequest(
    messages: [(role: "user", content: "Explain unified memory.")],
    maxTokens: 256, temperature: 0.9, continueFinalMessage: false))
{
    print(event.piece, terminator: "")
}
await session.unload()

// 3. List & download GGUF files into your app's sandbox container (resume + SHA-256)
let files = try await HuggingFaceModelPuller.listGGUFFiles(repo: "bartowski/SmolLM2-135M-Instruct-GGUF")
let result = try await HuggingFaceModelPuller.download(
    repo: "bartowski/SmolLM2-135M-Instruct-GGUF",
    filePath: files[0].path,
    to: appSupportModelsDirectory,
    expectedSHA256: files[0].sha256)
```

#### App Embedding & Sandbox Checklist

- **Metal toolchain (Xcode 27+):** A fresh Xcode installation cannot build `BasaltMetal` until the Metal Toolchain component is installed:
  ```bash
  xcodebuild -downloadComponent MetalToolchain
  ```
- **Resource bundle (`default.metallib`):** `BasaltMetal` compiles its `.metal` shaders into a SwiftPM resource bundle (`Basalt_BasaltMetal.bundle`, loaded via `Bundle.module`). Xcode app targets copy this automatically; apps assembled outside Xcode (`swift build` + manual `.app` bundle) must copy `Basalt_BasaltMetal.bundle` into `YourApp.app/Contents/Resources/`.
- **App Sandbox:**
  - ANE probing (`ANEGraphBackend.probe`) fails closed and falls back cleanly to Metal/CPU when Apple Neural Engine private services are blocked inside the App Sandbox.
  - Pass an explicit app-container directory to `HuggingFaceModelPuller.download(..., to:)` and `BasaltEngineSession(..., ssdCacheDirectory:)` so Basalt never writes to `~/.cache`.
  - Only the `com.apple.security.network.client` entitlement is needed for `HuggingFaceModelPuller`; offline inference needs no network entitlement.
- **Sampling defaults:** When `temperature > 0` and `topK` / `topP` / `minP` are omitted, `BasaltEngineSession` applies `SamplingDefaults.recommended(forArchitecture:)` (e.g. `topK: 64, topP: 0.95, minP: 0.05` on Gemma; `topK: 40, topP: 0.95, minP: 0.05` standard). Override per request, via `samplingDefaults:`, or server-wide with `basalt --serve --top-k ... --top-p ... --min-p ...`.
- **Swift toolchain:** Basalt targets Swift 6.4+ (`.swift-version` pins `6.4.0`, `StrictMemorySafety` enabled); newer 6.x toolchains are supported via `Package.swift` (`swift-tools-version: 6.4`).

See [`docs/swift-sdk.md`](docs/swift-sdk.md) for the complete library guide, `MetalKeyValueCache`, structured JSON decoding, and state/error contracts.

## Support Matrix

| Model family | Formats | Host (`Reference`/`BNNS`) | Compiled `Metal` | Full `ANE` | Notes |
| --- | --- | :---: | :---: | :---: | --- |
| Llama 3 / TinyLlama / SmolLM2 / Mistral | GGUF, MLX | Yes | Yes | Yes | RoPE, GQA, YaRN, `fp16`/K-quants/`IQ4_*`/`MLX4/8` |
| Qwen 2.5 / Qwen 3 (dense) | GGUF, MLX | Yes | Yes | Yes | QK-norm, attention bias, JSON Schema (`$defs`/`anyOf`/`oneOf`) |
| Qwen 3.5 dense hybrid (0.8B–9B) | GGUF | Yes | Yes | — | Gated DeltaNet + full attention, FP32 state + `RHT8` SSD snapshots; the linear-attention projections apart or fused (`attn_qkv_gate`, `ssm_beta_alpha`, llama.cpp's current converter) |
| Qwen 3.5 / 3.8 MoE (`qwen35moe`, `qwen3_5_moe_text`) | GGUF, MLX | Yes | Yes | — | Compiled GPU `moe_route_topk` + `gather_mm_*` + `moe_combine` + shared expert |
| Gemma 2 / Gemma 3 (uniform) | GGUF, MLX | Yes | Yes | — | Softcap, GeGLU, pre/post norm |
| Gemma 4 (E2B/E4B/12B/31B/26B-A4B) | GGUF, MLX | Yes | Yes | — | Per-layer SWA/global, PLE, KV-shared pruning, tied K/V, compiled MoE (`per_expert_scale`) |
| CLIP / SigLIP Vision Projectors (`mmproj`) | GGUF (`clip`) | Yes | Yes | — | ViT/SigLIP + MLP/linear/spatial-merge/Idefics3 pixel-shuffle (verified live on `SmolVLM-256M`) |

See [`docs/models-and-quantization.md`](docs/models-and-quantization.md) for every supported quantization scheme and refusal contract.

## Documentation

Start with the [**Documentation Index (`docs/README.md`)**](docs/README.md):

- **User Guides:** [Getting Started](docs/getting-started.md) · [Recipes](docs/recipes.md) · [CLI Options](docs/cli-options.md) · [HTTP & MCP Server](docs/server-and-api.md) · [Swift SDK & FoundationModels](docs/swift-sdk.md)
- **Deep Dives:** [Architecture & Products](docs/architecture.md) · [Accelerators (Metal, ANE, AMX, BNNS)](docs/accelerators.md) · [Models, Quantization & Vision](docs/models-and-quantization.md) · [Caching, Speculation & Structured JSON](docs/caching-and-speculation.md) · [Benchmarks & Verification](docs/benchmarks.md)
- **Engineering & Research:** [Project White Paper](docs/WHITE-PAPER.md) · [2025–2026 Frontier Research](docs/inference-frontier-2026.md) · [ADRs (`docs/adr/`)](docs/adr/) · [Roadmaps (`docs/roadmap/`)](docs/roadmap/) · [Native Rust AGX/HWX Workspace (`Native/`)](Native/README.md) · [Evidence-Classified Hardware Specs (`docs/domain/`)](docs/domain/)

## Quality Gate & Development

```bash
Scripts/quality.sh          # format, SwiftLint, analyzers (deadwood/dolly/arcleak), Rust Native/, Serve & root release tests
Scripts/quality.sh --check  # verify-only gate (pre-push & CI)
Scripts/fixtures.sh         # download & SHA-256-verify core model fixtures into /tmp/basalt-models
```

## Contributing, Security & Privacy

- **Contributing:** [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`AGENTS.md`](AGENTS.md)
- **Privacy:** Runs 100% offline except explicit `basalt pull` requests; zero telemetry or analytics. See [`PRIVACY.md`](PRIVACY.md).
- **Security & Signatures:** Private APIs are isolated to opt-in products; commits and tags are GPG-signed (`1BF1 901A 8C67 2E9B C12E 1B31 9FE7 C7E8 522E E497`). See [`SECURITY.md`](SECURITY.md).
- **License:** [MIT](LICENSE)
