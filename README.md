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

## Support Matrix

| Model family | Format | Host (`Reference` / `BNNS`) | Compiled `Metal` | Notes |
| --- | --- | --- | --- | --- |
| Llama 3 / TinyLlama / Mistral (dense) | GGUF, MLX | Supported | Supported | RoPE, GQA, YaRN, fp16/Q4_0/Q4_K/Q5_K/Q6_K/Q8_0/MLX4/8 |
| Qwen 2.5 / Qwen 3 (dense) | GGUF, MLX | Supported | Supported | QK-norm, attention bias, structured JSON decoding |
| Qwen 3.5 dense hybrid (0.8B, 2B, 4B, 9B) | GGUF | Supported | Supported | Gated DeltaNet + full attention (fp32 recurrent state) |
| Gemma 2 / Gemma 3 (uniform) | GGUF, MLX | Supported | Supported | Softcap, GeGLU, pre/post norm |
| Qwen 3.5 / 3.8 MoE, Gemma 4 mixed/PLE/SWA | — | In progress (`0027`) | Refused by name | Mixed-layer KV cache + Qwen3.5 MoE router implemented; full execution refuses cleanly until each slice is accepted |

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
