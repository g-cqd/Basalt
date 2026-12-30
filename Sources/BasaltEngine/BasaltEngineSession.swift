import AemiKernel
import BasaltAccelerate
import BasaltBackends
public import BasaltCore
import BasaltFormats
public import BasaltMetal
import BasaltStructured
import BasaltText
public import Foundation

#if ANE
    import BasaltANE
#endif

/// KV-cache precision / quantization mode selectable by CLI (`--kv-cache`) or API callers.
public enum KVCachePrecision: String, Sendable, CaseIterable {
    case float16 = "f16"
    case float32 = "f32"
    case kivi4 = "kivi4"
    case kivi2 = "kivi2"
    case tq4 = "tq4"
    case tq2 = "tq2"

    var storage: QuantisationScheme {
        switch self {
            case .float16: .none(.float16)
            case .float32: .none(.float32)
            case .kivi4: .kivi4
            case .kivi2: .kivi2
            case .tq4: .tq4
            case .tq2: .tq2
        }
    }
}

/// Serialized async session owning a loaded `LanguageModel`, `EmbeddingModel`, optional draft model
/// for cross-model speculative decoding, `GGUFTokenizer`, and a reusable GPU `MetalKeyValueCache`
/// providing real KV-cache prefix reuse across turns.
public actor BasaltEngineSession {
    public nonisolated let modelName: String
    public nonisolated let modelURL: URL
    public nonisolated let architecture: ArchitectureMetadata
    public nonisolated let tokenizer: GGUFTokenizer
    /// How this model marks its reasoning, or `nil` when it does not reason.
    public nonisolated let reasoningFormat: ReasoningFormat?
    /// The model's own chat template where it renders, and the added tokens its prompts map whole.
    nonisolated let promptFormat: ModelPromptFormat

    /// Whether the loaded model advertises fill-in-the-middle (FIM) tokens.
    public nonisolated var supportsFIM: Bool { promptFormat.fim != nil }
    public nonisolated let backendSummary: String
    /// Bytes of model file locked in memory (`lockWeights`), or 0.
    public nonisolated let lockedWeightBytes: Int
    public nonisolated let kvCachePrecision: KVCachePrecision
    public nonisolated let draftModelName: String?
    public nonisolated let dflashModelName: String?
    public nonisolated let visionModelName: String?
    public nonisolated let acceleratorMode: AcceleratorMode
    public nonisolated let effectiveAcceleratorMode: String
    public nonisolated let slotCount: Int
    public nonisolated let modelInfo: ModelInfo
    public nonisolated let samplingDefaults: SamplingDefaults

    /// Alias for `effectiveAcceleratorMode`.
    public nonisolated var effectiveAccelerator: String { effectiveAcceleratorMode }

    /// Detected Metal hardware tier (`metal30`, `metal31BFloat`, `metal40NAX`), or `nil` when CPU-only.
    public nonisolated var metalHardwareTierName: String? { metal?.hardwareTier.rawValue }

    /// Diagnostic Metal 4 / NAX capability summary for host apps, or `nil` when CPU-only.
    public nonisolated var metalCapabilitiesSummary: String? { metal?.metal4Capabilities.summary }

    struct PrefixCacheSlot {
        let cache: any KeyValueCache
        var tokens: [Int] = []
        var lastUsed: UInt64 = 0
        var inUse = false
    }

    struct SlotWaiter {
        let id: UInt64
        let continuation: CheckedContinuation<Void, Never>
    }

    var model: LanguageModel
    var draftModel: LanguageModel?
    var dflashDrafter: DFlashBlockHeadDrafter?
    var dflash2Model: DFlash2Model?
    var reusableDFlash2Cache: (any KeyValueCache)?
    var dflash2ResidentTokens: [Int] = []
    var hybridMTPHead: HybridDraftHead?
    var compiledMTPHead: CompiledDraftHead?
    var compiledMTPVerify: CompiledHybridVerify?
    var reusableMTPHeadCache: (any KeyValueCache)?
    var preparedHybridMTP = false
    var visionEncoder: VisionEncoder?
    var fullANE: FullANEHandle?
    let dispatcher: BackendDispatcher
    let embeddingModel: EmbeddingModel
    let metal: MetalBackend?
    let contextCapacity: Int
    let cacheBudgetBytes: Int
    var preparedPrefillWidths = false
    var preparedSpeculativeWidths = false
    var cachedAlphabet: TokenAlphabet?
    var isUnloaded = false

    /// Multi-slot LRU GPU/host KV prefix-cache pool (`--slots N`): retains up to `slotCount`
    /// independent warm conversations/agent prefixes simultaneously with exclusive per-request
    /// leasing so overlapping requests never collide on a shared KV cache.
    var slots: [PrefixCacheSlot] = []
    var slotWaiters: [SlotWaiter] = []
    var nextSlotWaiterID: UInt64 = 0
    var slotTick: UInt64 = 0
    var reusableDraftCache: (any KeyValueCache)?
    /// Optional content-addressed cold-SSD KV & hybrid boundary snapshot store (`--ssd-cache <dir>`).
    let ssdStore: SSDPrefixCacheStore?
    /// Known prompt boundary lengths saved to `ssdStore` for this model (enables fast `loadLongestBoundary`).
    var savedSSDBoundaries: Set<Int> = []
    /// `unsharedChatSuffix(for:)`'s measurements, by thinking mode; -1 where the two renderings shared nothing.
    var unsharedSuffixByThinking: [String: Int] = [:]
    let telemetryCounters = Lock(TelemetryCounters())
    var liveBatch = LiveBatchState()
    var memoryPressureMonitor: MemoryPressureMonitor?
    let baseWeights: ModelWeights
    var loraRegistry: [LoadedLoRA]

    public init(
        modelPath: String,
        modelName: String? = nil,
        draftModelPath: String? = nil,
        dflashModelPath: String? = nil,
        dflashFeatureEncoderFactory: DFlash2Model.FeatureEncoderFactory? = nil,
        mmprojPath: String? = nil,
        contextCapacity: Int = 4096,
        cacheBudgetBytes: Int = 2 * 1024 * 1024 * 1024,
        kvCachePrecision: KVCachePrecision = .float16,
        slotCount: Int = 4,
        ssdCacheDirectory: URL? = nil,
        acceleratorMode: AcceleratorMode = .metal,
        samplingDefaults: SamplingDefaults? = nil,
        precompilePrefill: Bool = false,
        lockWeights: Bool = false,
        loraAdapters: [(url: URL, scale: Float)] = [],
        progress: (@Sendable (EngineLoadPhase) -> Void)? = nil
    ) async throws {
        try await self.init(
            modelURL: URL(fileURLWithPath: modelPath),
            modelName: modelName,
            draftModelURL: draftModelPath.map { URL(fileURLWithPath: $0) },
            dflashModelURL: dflashModelPath.map { URL(fileURLWithPath: $0) },
            dflashFeatureEncoderFactory: dflashFeatureEncoderFactory,
            mmprojURL: mmprojPath.map { URL(fileURLWithPath: $0) },
            contextCapacity: contextCapacity,
            cacheBudgetBytes: cacheBudgetBytes,
            kvCachePrecision: kvCachePrecision,
            slotCount: slotCount,
            ssdCacheDirectory: ssdCacheDirectory,
            acceleratorMode: acceleratorMode,
            samplingDefaults: samplingDefaults,
            precompilePrefill: precompilePrefill,
            lockWeights: lockWeights,
            loraAdapters: loraAdapters,
            progress: progress)
    }

    public init(
        modelURL: URL,
        modelName: String? = nil,
        draftModelURL: URL? = nil,
        dflashModelURL: URL? = nil,
        dflashFeatureEncoderFactory: DFlash2Model.FeatureEncoderFactory? = nil,
        mmprojURL: URL? = nil,
        contextCapacity: Int = 4096,
        cacheBudgetBytes: Int = 2 * 1024 * 1024 * 1024,
        kvCachePrecision: KVCachePrecision = .float16,
        slotCount: Int = 4,
        ssdCacheDirectory: URL? = nil,
        acceleratorMode: AcceleratorMode = .metal,
        samplingDefaults: SamplingDefaults? = nil,
        precompilePrefill: Bool = false,
        lockWeights: Bool = false,
        loraAdapters: [(url: URL, scale: Float)] = [],
        progress: (@Sendable (EngineLoadPhase) -> Void)? = nil
    ) async throws {
        self.modelURL = modelURL
        self.modelName = modelName ?? modelURL.deletingPathExtension().lastPathComponent
        (self.contextCapacity, self.cacheBudgetBytes) = (contextCapacity, cacheBudgetBytes)
        (self.kvCachePrecision, self.acceleratorMode) = (kvCachePrecision, acceleratorMode)
        self.slotCount = Swift.max(1, slotCount)
        self.ssdStore = try ssdCacheDirectory.map { try SSDPrefixCacheStore(directory: $0) }

        let loader = ModelLoader(formats: [GGUFFormat.self, MLXFormat.self])
        let loaded = try Self.loadWeightsAndLoRAs(
            using: loader, at: modelURL, loraAdapters: loraAdapters, progress: progress)
        (self.baseWeights, self.loraRegistry) = (loaded.base, loaded.loaded)
        let weights = loaded.effective
        self.lockedWeightBytes = try Self.lockIfAsked(weights, lockWeights, progress: progress)
        let info = ModelInfo.from(weights: weights, url: modelURL)
        self.modelInfo = info
        self.samplingDefaults = samplingDefaults ?? info.recommendedSampling
        self.architecture = weights.architecture

        progress?(.loadingTokenizer)
        let tokenizer = try GGUFTokenizer(weights: weights)
        self.tokenizer = tokenizer
        let promptFormat = ModelPromptFormat(weights: weights, tokenizer: tokenizer)
        (self.promptFormat, self.reasoningFormat) = (promptFormat, promptFormat.reasoning)

        progress?(.probingBackends)
        let discovered = try Self.discoverBackends(mode: acceleratorMode)
        let detectedMetal = discovered.metal
        self.metal = detectedMetal

        progress?(.buildingModel)
        let dispatcher = BackendDispatcher(backends: discovered.backends)
        self.dispatcher = dispatcher
        var lm = try LanguageModel(
            weights: weights, dispatcher: dispatcher, allowLayerVariation: true,
            expertBank: Self.autoExpertBank(for: weights, fileSizeBytes: Int(info.fileSizeBytes)))
        let aneConfig = await Self.installANE(
            on: &lm, weights: weights, contextCapacity: contextCapacity,
            mode: acceleratorMode, discovered: discovered)
        self.fullANE = aneConfig.fullANE
        self.effectiveAcceleratorMode = Self.resolveEffectiveAccelerator(
            aneNote: aneConfig.note, hasMetal: detectedMetal != nil)
        self.backendSummary =
            aneConfig.note.map { "\(discovered.summary) [\($0)]" } ?? discovered.summary
        self.embeddingModel = try EmbeddingModel(
            weights: weights, dispatcher: dispatcher,
            configuration: EmbeddingConfiguration(
                isBidirectional: false, pooling: .lastToken, l2Normalise: true),
            allowLayerVariation: true)

        let aux = try await Self.loadAuxiliaryModels(
            AuxiliaryLoadContext(
                loader: loader, targetModel: lm, dispatcher: dispatcher,
                detectedMetal: detectedMetal, contextCapacity: contextCapacity,
                cacheBudgetBytes: cacheBudgetBytes, draftModelURL: draftModelURL,
                dflashModelURL: dflashModelURL,
                dflashFeatureEncoderFactory: dflashFeatureEncoderFactory,
                mmprojURL: mmprojURL, progress: progress))
        (self.draftModel, self.draftModelName, self.reusableDraftCache) =
            (aux.draftModel, aux.draftModelName, aux.draftCache)
        (self.dflashDrafter, self.dflash2Model, self.reusableDFlash2Cache, self.dflashModelName) =
            (aux.dflashDrafter, aux.dflash2Model, aux.dflash2Cache, aux.dflashModelName)
        (self.visionEncoder, self.visionModelName) = (aux.visionEncoder, aux.visionModelName)

        if let detectedMetal {
            progress?(.compilingDecode)
            let probeShape = try Self.makeShape(
                architecture: weights.architecture, support: lm.support,
                capacity: contextCapacity, precision: kvCachePrecision,
                budgetBytes: cacheBudgetBytes)
            let probeCache = try MetalKeyValueCache(shape: probeShape, on: detectedMetal)
            let (prepared, _) = await lm.preparingDecode(over: probeCache)
            lm = prepared
            let dflashTaps = aux.dflash2Model?.metadata.targetLayers ?? []
            let widths = Self.initialPrefillWidths(
                precompilePrefill: precompilePrefill, contextCapacity: contextCapacity,
                dflashBlockSize: aux.dflash2Model?.metadata.blockSize)
            if !widths.isEmpty {
                progress?(.compilingPrefill)
                lm = await lm.preparingPrefill(widths: widths, over: probeCache, captureLayerInputs: dflashTaps).model
                if precompilePrefill { self.preparedPrefillWidths = true }
            }
            self.slots = [PrefixCacheSlot(cache: probeCache)]
        }
        self.model = lm
        installMemoryPressureMonitor()
        progress?(.ready)
    }

    private static func initialPrefillWidths(
        precompilePrefill: Bool, contextCapacity: Int, dflashBlockSize: Int?
    ) -> [Int] {
        var widths =
            precompilePrefill ? [8, 32, 128, 512].filter { $0 <= contextCapacity } : []
        if let block = dflashBlockSize, block <= contextCapacity, !widths.contains(block) {
            widths.append(block)
        }
        return widths
    }

    /// Releases GPU KV caches, auxiliary draft/vision encoders, ANE pipelines, and cached grammar
    /// state so an embedding app can immediately reclaim unified memory before dropping the session.
    private static func loadWeightsAndLoRAs(
        using loader: ModelLoader, at modelURL: URL, loraAdapters: [(url: URL, scale: Float)],
        progress: (@Sendable (EngineLoadPhase) -> Void)?
    ) throws -> (base: ModelWeights, effective: ModelWeights, loaded: [LoadedLoRA]) {
        progress?(.mappingWeights)
        let base = try loader.load(at: modelURL)
        var effective = base
        var loaded: [LoadedLoRA] = []
        for (index, spec) in loraAdapters.enumerated() {
            let adapter = try GGUFLoRAAdapter.load(at: spec.url)
            loaded.append(LoadedLoRA(id: index, path: spec.url.path, adapter: adapter, scale: spec.scale))
            if spec.scale != 0 {
                effective = try adapter.apply(to: effective, scale: spec.scale)
            }
        }
        return (base, effective, loaded)
    }

    public func unload() {
        isUnloaded = true
        memoryPressureMonitor = nil
        for slot in slots { slot.cache.reset() }
        slots.removeAll(keepingCapacity: false)
        reusableDraftCache?.reset()
        reusableDraftCache = nil
        draftModel = nil
        dflashDrafter = nil
        dflash2Model = nil
        reusableDFlash2Cache = nil
        dflash2ResidentTokens = []
        hybridMTPHead = nil
        compiledMTPHead = nil
        compiledMTPVerify = nil
        reusableMTPHeadCache?.reset()
        reusableMTPHeadCache = nil
        preparedHybridMTP = false
        visionEncoder = nil
        #if ANE
            fullANE = nil
        #endif
        cachedAlphabet = nil
        let pending = slotWaiters
        slotWaiters.removeAll(keepingCapacity: false)
        for waiter in pending { waiter.continuation.resume() }
    }

    /// Attaches a pre-built `VisionEncoder` (for custom / synthetic multimodal testing or embedding).
    public func attachVisionEncoder(_ encoder: VisionEncoder) {
        self.visionEncoder = encoder
    }

    /// Builds a cached 2-stage zero-calibration `FastLmHead` for this session's output projection
    /// (`output.weight` / `lm_head.weight` or tied embedding), or returns `nil` if CPU-only or unsupported.
    public func makeFastLmHead(
        sketchDimension: Int = 64,
        candidateCount: Int = 256
    ) -> FastLmHead? {
        guard let metal,
            let weights = Self.lmHeadWeightView(
                in: baseWeights, tiesWordEmbeddings: model.tiesWordEmbeddings)
        else { return nil }
        return metal.makeFastLmHeadIfSupported(
            weights: weights,
            sketchDimension: sketchDimension,
            candidateCount: candidateCount)
    }

    private static func lmHeadWeightView(
        in weights: ModelWeights, tiesWordEmbeddings: Bool
    ) -> TensorView? {
        let conventions: [(embedding: String, head: String)] = [
            ("token_embd.weight", "output.weight"),
            ("model.embed_tokens.weight", "lm_head.weight")
        ]
        for pair in conventions where weights.contains(pair.embedding) {
            let name = (!tiesWordEmbeddings && weights.contains(pair.head)) ? pair.head : pair.embedding
            return try? weights.view(of: name)
        }
        return nil
    }
}

extension BasaltEngineSession {
    /// Tokenizes `text` into GGUF token IDs.
    public func tokenize(_ text: String) -> [Int] {
        tokenizer.encode(text)
    }

    /// Detokenizes token IDs back to UTF-8 text.
    public func detokenize(_ tokens: [Int]) -> String {
        tokenizer.decode(tokens, skipSpecial: false)
    }

    /// Returns the total resident tokens across all warm KV-cache prefix slots.
    public var residentPrefixLength: Int {
        slots.reduce(0) { $0 + $1.tokens.count }
    }

    /// Number of currently allocated KV-cache slots.
    public var activeSlotCount: Int {
        slots.count
    }

    /// Runs a full completion request (non-streaming), automatically using real KV-cache prefix reuse,
    /// `JSONGrammar` + canonical-BPE GaaD, `SuffixDrafter`, and optional cross-model speculation.
    public func generate(_ request: GenerationRequest) async throws -> GenerationResult {
        let t0 = ContinuousClock.now
        var pieces: [String] = []
        var reasoning: [String] = []
        var reasoningTokens = 0
        var promptTokens = 0
        var cachedTokensCount = 0
        var completionTokens = 0
        var finishReason = "stop"
        var toolCalls: [ToolCallWire] = []
        var logprobs: [TokenLogprobEntry] = []
        let stream = streamGenerate(request)
        for try await event in stream {
            logprobs.append(contentsOf: event.logprobs)
            if !event.piece.isEmpty { pieces.append(event.piece) }
            if !event.reasoning.isEmpty { reasoning.append(event.reasoning) }
            if event.isDone {
                reasoningTokens = event.reasoningTokens
                promptTokens = event.promptTokens
                cachedTokensCount = event.cachedPromptTokens
                completionTokens = event.completionTokens
                finishReason = event.finishReason ?? "stop"
                toolCalls = event.toolCalls
            }
        }
        let elapsed = ContinuousClock.now - t0
        let sec = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
        return GenerationResult(
            text: pieces.joined(), reasoning: reasoning.joined(), reasoningTokens: reasoningTokens,
            toolCalls: toolCalls, promptTokens: promptTokens,
            cachedPromptTokens: cachedTokensCount, completionTokens: completionTokens,
            finishReason: finishReason, durationSeconds: sec, seed: request.seed, logprobs: logprobs)
    }

    /// Streams verified text pieces live token-by-token while maintaining GPU KV-cache prefix reuse.
    /// Convenience alias for `streamGenerate(_:)`.
    public nonisolated func stream(
        _ request: GenerationRequest
    ) -> AsyncThrowingStream<StreamEvent, any Error> {
        streamGenerate(request)
    }

    public nonisolated func streamGenerate(
        _ request: GenerationRequest
    ) -> AsyncThrowingStream<StreamEvent, any Error> {
        AsyncThrowingStream { continuation in
            let cancelled = CancellationFlag()
            let task = Task {
                do {
                    try await self.executeStream(request, continuation: continuation, cancelled: cancelled)
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in
                cancelled.cancel()
                task.cancel()
            }
        }
    }
}

extension BasaltEngineSession {
    /// Generates an L2-normalised embedding vector for `input`.
    public func embed(_ input: String) throws -> (vector: [Float], promptTokens: Int) {
        let tokens = tokenizer.encode(input)
        guard !tokens.isEmpty else { return ([], 0) }
        let cache = try makeCache()
        let vec = try embeddingModel.embed(tokens: tokens, cache: cache)
        return (vec, tokens.count)
    }
}

extension BasaltEngineSession {
    // MARK: - Internal Helpers (shared with BasaltEngineSession+Execution)

    func buildGrammarConstraint(
        schemaJSON: String?, regexPattern: String? = nil, gbnfGrammar: String? = nil
    ) throws -> (any DecodingConstraint)? {
        let hasSchema = schemaJSON.map { !$0.isEmpty } ?? false
        let hasRegex = regexPattern.map { !$0.isEmpty } ?? false
        let hasGBNF = gbnfGrammar.map { !$0.isEmpty } ?? false
        guard hasSchema || hasRegex || hasGBNF else { return nil }
        let alphabet: TokenAlphabet
        if let cached = cachedAlphabet {
            alphabet = cached
        } else {
            let built = try tokenizer.makeTokenAlphabet()
            cachedAlphabet = built
            alphabet = built
        }
        if let schemaJSON, !schemaJSON.isEmpty {
            return GrammarConstraint(grammar: try JSONGrammar(schema: schemaJSON), alphabet: alphabet)
        }
        if let regexPattern, !regexPattern.isEmpty {
            return GrammarConstraint(grammar: try RegexGrammar(pattern: regexPattern), alphabet: alphabet)
        }
        if let gbnfGrammar, !gbnfGrammar.isEmpty {
            return GrammarConstraint(grammar: try GBNFGrammar(source: gbnfGrammar), alphabet: alphabet)
        }
        return nil
    }
}

/// Convenience top-level alias for `BasaltEngineSession.GenerationRequest`.
public typealias ChatGenerationRequest = BasaltEngineSession.GenerationRequest
