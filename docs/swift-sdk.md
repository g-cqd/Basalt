# Swift SDK & Apple FoundationModels

Basalt ships as a modular Swift 6 package (`StrictMemorySafety`, complete concurrency checking, warnings-as-errors) so applications link only the layers and SDK surfaces they want.

## Choosing Products

Add `Basalt` to your `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/g-cqd/Basalt.git", branch: "main")
]
```

- **Public Apple SDK only (App Store / hardened sandbox safe):** link `BasaltCore`, `BasaltFormats`, `BasaltText`, `BasaltStructured`, `BasaltBackends`, `BasaltMetal`, `BasaltAccelerate`, `BasaltMPS`, and/or `BasaltFoundationModels`. None of these products reference private frameworks or reserved instructions.
- **Opt-in hardware research / private-API products:** link `BasaltANE` (`AppleNeuralEngine`), `BasaltAMX` (reserved AArch64 opcodes), `BasaltSilicon` (standalone AGX2/AGX3 binary-archive + NEON ANE HWX + zero-copy Metal↔ANE + AMX SDK with zero LLM/tokenizer dependencies), `BasaltMPSGraph` (one private KVC key), or `CBasaltMeter` (`IOReport`) only when explicitly desired.
- **Trait `HuggingFaceTokenizers`:** Opt-in (disabled by default) because `huggingface/swift-transformers` currently caps `swift-crypto < 5.0.0` while the `Aemi` family uses `swift-crypto 5.2+`. With the default configuration, `BasaltText` resolves cleanly on `swift-crypto 5.x` using native `GGUFTokenizer` (`NativeGGUFTokenizer.swift`) + `ChatTemplate`; opt in via `traits: ["HuggingFaceTokenizers"]` only when using `swift-crypto < 5`.

## Option A: Apple `FoundationModels` Integration (Simplest)

`BasaltFoundationModels` implements `FoundationModels.LanguageModel` and `LanguageModelExecutor`, letting you drop any local GGUF model directly into Apple's `LanguageModelSession`:

```swift
import BasaltFoundationModels
import FoundationModels

let model = BasaltLanguageModel(
    path: "/path/to/Qwen3-0.6B-Q8_0.gguf",
    contextCapacity: 4096
)
let session = LanguageModelSession(
    model: model,
    instructions: "Answer concisely and accurately."
)

// Standard response
let response = try await session.respond(to: "What is unified memory?")
print(response.content)

// Streaming snapshots
for try await snapshot in session.streamResponse(to: "List three Metal shader tips.") {
    print(snapshot.content)
}
```

`BasaltLanguageModelExecutor` automatically handles:
- Compiled Metal decode graphs + KV-cache prefix reuse across turns via `RadixPrefixCache`.
- `@Generable` guided generation compiled directly into Basalt's `JSONGrammar` constraint + GaaD; on reasoning models with thinking enabled (`thinking` / `thinkingBudget`), the model thinks freely into `Transcript.Entry.reasoning` first and the grammar engages once the reasoning block closes.
- `Tool` definitions and multi-turn `Transcript` rendering.

## Option B: Direct Engine API (`BasaltCore` + `BasaltMetal`)

Use the core engine directly for full control over backends, GPU KV caches, multimodal vision, ANE prefill, and custom sampling:

```swift
import BasaltBackends
import BasaltCore
import BasaltFormats
import BasaltMetal
import BasaltText

// 1. Load weights & tokenizer
let weights = try GGUFFormat().load(at: modelURL)
let tokenizer = try ModelTokenizer.load(from: weights)

// 2. Probe Metal + register ReferenceBackend fallback
var backends: [any ComputeBackend] = []
var metalBackend: MetalBackend?
if case .available(let metal) = MetalBackend.probe(calibration: .unmeasured) {
    backends.append(metal)
    metalBackend = metal
}
backends.append(ReferenceBackend())
let dispatcher = BackendDispatcher(backends: backends)

// 3. Construct model and GPU-resident KV cache
var model = try LanguageModel(weights: weights, dispatcher: dispatcher)
let cacheShape = try KeyValueCacheShape(
    architecture: weights.architecture,
    capacity: 4096,
    storage: .none(.float16), // or .kivi4 / .kivi2 / .none(.float32)
    eviction: .refuse,
    budgetBytes: 512 << 20
)
let cache: any KeyValueCache =
    if let metalBackend {
        try MetalKeyValueCache(context: metalBackend.context, shape: cacheShape)
    } else {
        try InMemoryKeyValueCache(shape: cacheShape)
    }

// 4. Stream tokens
let prompt = tokenizer.encode("Explain grouped-query attention.")
let stream = model.stream(
    prompt: prompt,
    options: GenerationOptions(maximumTokens: 128, policy: .greedy),
    cache: cache
)
for try await tokenID in stream {
    print(tokenizer.decode([tokenID]), terminator: "")
}

// 5. Explicitly reset before starting a new independent sequence
cache.reset()
```

### Constrained JSON Generation (`BasaltStructured`)

```swift
import BasaltStructured

let alphabet = try TokenAlphabet(tokenizer: tokenizer, vocabularySize: weights.architecture.vocabularySize)
let grammar = try JSONGrammar(schemaJSON: schemaString)
let constraint = try JSONConstraint(grammar: grammar, alphabet: alphabet)

let options = GenerationOptions(
    maximumTokens: 256,
    policy: .greedy,
    constraint: constraint
)
```

### Multimodal Vision-Language (`VisionEncoder` + `LanguageModel+Multimodal`)

```swift
let mmWeights = try GGUFFormat().load(at: mmprojURL)
let visionEncoder = try VisionEncoder(weights: mmWeights, dispatcher: dispatcher)
let imageEmbeddings = try visionEncoder.encode(preprocessedImage)
let logits = try model.prefillMultimodalSegments(
    segments: [.tokens(prefixIDs), .embeddings(imageEmbeddings), .tokens(suffixIDs)],
    cache: cache
)
```

### Full Fused ANE Prefill → Metal Decode (`BasaltANE`)

```swift
import BasaltANE

let ane = try ANEFullTransformer(
    weights: weights,
    prefillChunkWidth: 256,
    enableDecode: false // Killer Combo: ANE prefill only, Metal handles decode
)
let lastHidden = try ane.prefillNormalisedLastState(
    prompt: prompt,
    into: metalCache // conforms to ChannelMajorFP16KeyValueSink
)
```

### Option C: Standalone Accelerator SDK (`BasaltSilicon` — Zero LLM Dependencies)

For game engines, shader pipelines, real-time path-tracing denoisers, Neural Radiance Caches, or AGX binary-archive tooling:

```swift
import BasaltSilicon
import Metal

let device = MTLCreateSystemDefaultDevice()!
let caps = SiliconCapabilities.probe(device: device)

// 1. Audit translated or compiled Metal binary archives on AGX2 (M1/M2) or AGX3 (M3+)
let archiveData = try Data(contentsOf: archiveURL)
let agx2Audits = AGXBinaryArchive.auditAGX2Slices(in: archiveData)
let agx3Audits = AGXBinaryArchive.auditAGX3Slices(in: archiveData)

// 2. Native NEON-compiled ANE shader + zero-copy Metal <-> ANE hardware pipelining
if caps.supportsPrecompiledHWX {
    let shader = try ANEShader.compileNativeDense(
        inputChannels: 256, outputChannels: 256, spatialWidth: 64,
        precision: .int4, activation: .silu,
        weights: packedInt4Weights, scalesFP16: scales
    )
    let bridge = try MetalANEEventBridge(device: device)
    let inBuf = try shader.sharedInputBuffer(at: 0, device: device)
    let outBuf = try shader.sharedOutputBuffer(at: 0, device: device)
    // Metal encodes into inBuf.metalBuffer -> cb.encodeSignalEvent(bridge.gpuToANEEvent, value: 1)
    try shader.enqueueAsync(events: bridge, waitValue: 1, signalValue: 1)
    // Next Metal pass -> cb.encodeWaitForEvent(bridge.aneToGPUEvent, value: 1) -> reads outBuf.metalBuffer
}

// 3. Standalone AMX FP16 / BF16 / GENLUT Q4xINT8 GEMM
if caps.hasAMXGenLUT, let packed = AMXCompute.packQ4Int8(weights: w4, rows: n, inner: k) {
    let out = try AMXCompute.gemmQ4Int8(activations: actInt8, packedWeights: packed, m: m)
}
```

## State & Error Contract

Basalt is strictly **fail-closed**:

| Guarantee | Behavior |
| --- | --- |
| **Untrusted checkpoints** | Overflowing extents, truncated data sections, misaligned quant blocks, mismatched MLX shard planes, or unknown model features throw typed `EngineError` values before allocating memory. |
| **Refuse rather than approximate** | Unsupported architectural terms throw `EngineError.unsupportedFeature(...)` naming the exact term rather than producing plausible wrong tokens. |
| **Explicit cache lifecycle** | Starting a new generation on a non-empty cache throws `EngineError.cacheNotEmpty`. Call `cache.reset()`, or pass `resumingAt:` to `LanguageModel.stream` to continue from a cache that holds exactly that prompt prefix (truncated, or restored with `restorePrefixCheckpoint()` on a hybrid cache). |
| **Failure quarantine** | Any mid-forward failure (dense or hybrid) marks `cache.isIntact == false` and rejects further forwards with `EngineError.cacheStateInvalid` until `cache.reset()`. |
| **No shared-cache concurrency** | A `KeyValueCache` is owned by one sequence at a time; use `BasaltEngineSession`'s slot pool or `BatchedDecodeScheduler` for concurrent requests. |
| **Runtime capability probing** | Optional accelerators (`MetalBackend`, `ANEGraphBackend`, `AMXBackend`, `AccelerateBackend`, `MPSMatrixBackend`, `MPSGraphBackend`, `SMEBackend`) return `.available(...)` or `.unavailable(reason:)` rather than crashing. |
