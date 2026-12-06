import BasaltANE
import BasaltAccelerate
import BasaltBackends
public import BasaltCore
import BasaltFormats
import BasaltMetal
import BasaltStructured
public import Foundation

/// KV-cache precision / quantization mode selectable by CLI (`--kv-cache`) or API callers.
public enum KVCachePrecision: String, Sendable, CaseIterable {
    case float16 = "f16"
    case float32 = "f32"
    case kivi4 = "kivi4"
    case kivi2 = "kivi2"

    var storage: QuantisationScheme {
        switch self {
            case .float16: .none(.float16)
            case .float32: .none(.float32)
            case .kivi4: .kivi4
            case .kivi2: .kivi2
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
    public nonisolated let backendSummary: String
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
    var visionEncoder: VisionEncoder?
    var fullANE: ANEFullTransformer?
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

    public init(
        modelPath: String,
        modelName: String? = nil,
        draftModelPath: String? = nil,
        dflashModelPath: String? = nil,
        mmprojPath: String? = nil,
        contextCapacity: Int = 4096,
        cacheBudgetBytes: Int = 2 * 1024 * 1024 * 1024,
        kvCachePrecision: KVCachePrecision = .float16,
        slotCount: Int = 4,
        ssdCacheDirectory: URL? = nil,
        acceleratorMode: AcceleratorMode = .metal,
        samplingDefaults: SamplingDefaults? = nil,
        precompilePrefill: Bool = false,
        progress: (@Sendable (EngineLoadPhase) -> Void)? = nil
    ) async throws {
        try await self.init(
            modelURL: URL(fileURLWithPath: modelPath),
            modelName: modelName,
            draftModelURL: draftModelPath.map { URL(fileURLWithPath: $0) },
            dflashModelURL: dflashModelPath.map { URL(fileURLWithPath: $0) },
            mmprojURL: mmprojPath.map { URL(fileURLWithPath: $0) },
            contextCapacity: contextCapacity,
            cacheBudgetBytes: cacheBudgetBytes,
            kvCachePrecision: kvCachePrecision,
            slotCount: slotCount,
            ssdCacheDirectory: ssdCacheDirectory,
            acceleratorMode: acceleratorMode,
            samplingDefaults: samplingDefaults,
            precompilePrefill: precompilePrefill,
            progress: progress)
    }

    public init(
        modelURL: URL,
        modelName: String? = nil,
        draftModelURL: URL? = nil,
        dflashModelURL: URL? = nil,
        mmprojURL: URL? = nil,
        contextCapacity: Int = 4096,
        cacheBudgetBytes: Int = 2 * 1024 * 1024 * 1024,
        kvCachePrecision: KVCachePrecision = .float16,
        slotCount: Int = 4,
        ssdCacheDirectory: URL? = nil,
        acceleratorMode: AcceleratorMode = .metal,
        samplingDefaults: SamplingDefaults? = nil,
        precompilePrefill: Bool = false,
        progress: (@Sendable (EngineLoadPhase) -> Void)? = nil
    ) async throws {
        self.modelURL = modelURL
        self.modelName = modelName ?? modelURL.deletingPathExtension().lastPathComponent
        self.contextCapacity = contextCapacity
        self.cacheBudgetBytes = cacheBudgetBytes
        self.kvCachePrecision = kvCachePrecision
        self.acceleratorMode = acceleratorMode
        self.slotCount = Swift.max(1, slotCount)
        self.ssdStore = try ssdCacheDirectory.map { try SSDPrefixCacheStore(directory: $0) }

        progress?(.mappingWeights)
        let loader = ModelLoader(formats: [GGUFFormat.self, MLXFormat.self])
        let weights = try loader.load(at: modelURL)
        let info = ModelInfo.from(weights: weights, url: modelURL)
        self.modelInfo = info
        self.samplingDefaults = samplingDefaults ?? info.recommendedSampling
        self.architecture = weights.architecture

        progress?(.loadingTokenizer)
        self.tokenizer = try GGUFTokenizer(weights: weights)

        progress?(.probingBackends)
        let discovered = try Self.discoverBackends(mode: acceleratorMode)
        let detectedMetal = discovered.metal
        self.metal = detectedMetal

        progress?(.buildingModel)
        let dispatcher = BackendDispatcher(backends: discovered.backends)
        self.dispatcher = dispatcher
        var lm = try LanguageModel(
            weights: weights, dispatcher: dispatcher, allowLayerVariation: true)
        let aneConfig = await Self.configureANEAcceleration(
            on: &lm, weights: weights, contextCapacity: contextCapacity, mode: acceleratorMode,
            ane: discovered.ane, metal: detectedMetal)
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

        if let detectedMetal {
            progress?(.compilingDecode)
            let probeShape = try Self.makeShape(
                architecture: weights.architecture, support: lm.support,
                capacity: contextCapacity, precision: kvCachePrecision,
                budgetBytes: cacheBudgetBytes)
            let probeCache = try MetalKeyValueCache(shape: probeShape, on: detectedMetal)
            let (prepared, _) = await lm.preparingDecode(over: probeCache)
            lm = prepared
            if precompilePrefill {
                progress?(.compilingPrefill)
                let widths = [4, 8, 16, 32, 64, 128, 256].filter { $0 <= contextCapacity }
                if !widths.isEmpty {
                    let (withPrefill, _) = await lm.preparingPrefill(widths: widths, over: probeCache)
                    lm = withPrefill
                    self.preparedPrefillWidths = true
                }
            }
            self.slots = [PrefixCacheSlot(cache: probeCache)]
        }
        self.model = lm

        let aux = try await Self.loadAuxiliaryModels(
            AuxiliaryLoadContext(
                loader: loader, targetModel: lm, dispatcher: dispatcher,
                detectedMetal: detectedMetal, contextCapacity: contextCapacity,
                cacheBudgetBytes: cacheBudgetBytes, draftModelURL: draftModelURL,
                dflashModelURL: dflashModelURL, mmprojURL: mmprojURL, progress: progress))
        self.draftModel = aux.draftModel
        self.draftModelName = aux.draftModelName
        self.reusableDraftCache = aux.draftCache
        self.dflashDrafter = aux.dflashDrafter
        self.dflashModelName = aux.dflashModelName
        self.visionEncoder = aux.visionEncoder
        self.visionModelName = aux.visionModelName
        progress?(.ready)
    }

    /// Releases GPU KV caches, auxiliary draft/vision encoders, ANE pipelines, and cached grammar
    /// state so an embedding app can immediately reclaim unified memory before dropping the session.
    public func unload() {
        isUnloaded = true
        for slot in slots { slot.cache.reset() }
        slots.removeAll(keepingCapacity: false)
        reusableDraftCache?.reset()
        reusableDraftCache = nil
        draftModel = nil
        dflashDrafter = nil
        visionEncoder = nil
        fullANE = nil
        cachedAlphabet = nil
        let pending = slotWaiters
        slotWaiters.removeAll(keepingCapacity: false)
        for waiter in pending { waiter.continuation.resume() }
    }

    /// Attaches a pre-built `VisionEncoder` (for custom / synthetic multimodal testing or embedding).
    public func attachVisionEncoder(_ encoder: VisionEncoder) {
        self.visionEncoder = encoder
    }
}

extension BasaltEngineSession {
    public struct GenerationRequest: Sendable {
        public let messages: [(role: String, content: String)]
        public let rawPrompt: String?
        public let maxTokens: Int
        public let temperature: Float
        public let topP: Float?
        public let topK: Int?
        public let minP: Float?
        public let typicalP: Float?
        public let topNSigma: Float?
        public let presencePenalty: Float
        public let frequencyPenalty: Float
        public let repetitionPenalty: Float
        public let dryMultiplier: Float
        public let dryBase: Float
        public let dryAllowedLength: Int
        public let seed: UInt64
        public let stopStrings: [String]
        public let logitBias: [Int: Float]
        public let jsonSchema: String?
        public let tools: [ToolDefinitionWire]
        public let imageSources: [String]
        public let speculate: Bool
        public let continueFinalMessage: Bool

        public init(
            messages: [(role: String, content: String)] = [],
            rawPrompt: String? = nil,
            maxTokens: Int = 256,
            temperature: Float = 0.0,
            topP: Float? = nil,
            topK: Int? = nil,
            minP: Float? = nil,
            typicalP: Float? = nil,
            topNSigma: Float? = nil,
            presencePenalty: Float = 0,
            frequencyPenalty: Float = 0,
            repetitionPenalty: Float = 1,
            dryMultiplier: Float = 0,
            dryBase: Float = 1.75,
            dryAllowedLength: Int = 2,
            seed: UInt64 = 0,
            stopStrings: [String] = [],
            logitBias: [Int: Float] = [:],
            jsonSchema: String? = nil,
            tools: [ToolDefinitionWire] = [],
            imageSources: [String] = [],
            speculate: Bool = true,
            continueFinalMessage: Bool = false
        ) {
            self.messages = messages
            self.rawPrompt = rawPrompt
            self.maxTokens = Swift.max(1, maxTokens)
            self.temperature = temperature
            self.topP = topP
            self.topK = topK
            self.minP = minP
            self.typicalP = typicalP
            self.topNSigma = topNSigma
            self.presencePenalty = presencePenalty
            self.frequencyPenalty = frequencyPenalty
            self.repetitionPenalty = repetitionPenalty
            self.dryMultiplier = dryMultiplier
            self.dryBase = dryBase
            self.dryAllowedLength = dryAllowedLength
            self.seed = seed
            self.stopStrings = stopStrings
            self.logitBias = logitBias
            self.jsonSchema = jsonSchema
            self.tools = tools
            self.imageSources = imageSources
            self.speculate = speculate
            self.continueFinalMessage = continueFinalMessage
        }
    }

    public struct GenerationResult: Sendable {
        public let text: String
        public let toolCalls: [ToolCallWire]
        public let promptTokens: Int
        public let cachedPromptTokens: Int
        public let completionTokens: Int
        public let finishReason: String
        public let durationSeconds: Double
        public let seed: UInt64
    }

    public struct StreamEvent: Sendable {
        public let piece: String
        public let isDone: Bool
        public let promptTokens: Int
        public let cachedPromptTokens: Int
        public let completionTokens: Int
        public let finishReason: String?
        public let toolCalls: [ToolCallWire]
    }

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
        var promptTokens = 0
        var cachedTokensCount = 0
        var completionTokens = 0
        var finishReason = "stop"
        var toolCalls: [ToolCallWire] = []
        let stream = streamGenerate(request)
        for try await event in stream {
            if !event.piece.isEmpty { pieces.append(event.piece) }
            if event.isDone {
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
            text: pieces.joined(), toolCalls: toolCalls, promptTokens: promptTokens,
            cachedPromptTokens: cachedTokensCount, completionTokens: completionTokens,
            finishReason: finishReason, durationSeconds: sec, seed: request.seed)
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
            let task = Task {
                do {
                    try await self.executeStream(request, continuation: continuation)
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}

extension BasaltEngineSession {
    /// Runs a batch of concurrent generation requests through `BatchedDecodeScheduler`, allocating
    /// isolated `KeyValueCache` instances and stepping them round-robin so no single long request
    /// starves concurrent callers.
    public func generateBatch(
        _ requests: [GenerationRequest],
        maxBatchSize: Int = 8
    ) throws -> [GenerationResult] {
        guard !requests.isEmpty else { return [] }
        let t0 = ContinuousClock.now
        var specs: [BatchedDecodeScheduler.SequenceSpec] = []
        var caches: [any KeyValueCache] = []
        specs.reserveCapacity(requests.count)
        caches.reserveCapacity(requests.count)
        for (idx, req) in requests.enumerated() {
            let prompt = buildPromptTokens(for: req)
            let opts = buildGenerationOptions(for: req)
            specs.append(
                BatchedDecodeScheduler.SequenceSpec(
                    id: "req-\(idx)", prompt: prompt, maxTokens: opts.maximumTokens,
                    policy: opts.policy, seed: opts.seed, stopTokens: opts.stopTokens))
            caches.append(try makeCache())
        }
        let scheduler = BatchedDecodeScheduler(model: model, maxBatchSize: maxBatchSize)
        let outputs = try scheduler.runInterleaved(sequences: specs, caches: caches)
        let elapsed = ContinuousClock.now - t0
        let sec = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
        return zip(specs, outputs)
            .map { spec, out in
                let text = tokenizer.decode(out.tokens, skipSpecial: true)
                let reason = out.finishedByStop ? "stop" : "length"
                return GenerationResult(
                    text: text, toolCalls: [], promptTokens: spec.prompt.count,
                    cachedPromptTokens: 0, completionTokens: out.tokens.count,
                    finishReason: reason, durationSeconds: sec, seed: spec.seed)
            }
    }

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

    func buildPromptTokens(for request: GenerationRequest) -> [Int] {
        if let raw = request.rawPrompt { return tokenizer.encode(raw) }
        var turns = request.messages
        var extraSystem: [String] = []
        if !request.tools.isEmpty { extraSystem.append(Self.renderToolPrompt(request.tools)) }
        if let schema = request.jsonSchema, !schema.isEmpty {
            extraSystem.append(
                "Respond ONLY with a single valid JSON document matching this JSON Schema:\n\(schema)")
        }
        if !extraSystem.isEmpty {
            let appendix = extraSystem.joined(separator: "\n\n")
            if let idx = turns.firstIndex(where: { $0.role == "system" }) {
                turns[idx].content += "\n\n" + appendix
            } else {
                turns.insert((role: "system", content: appendix), at: 0)
            }
        }
        return tokenizer.formatChat(turns, continueFinalMessage: request.continueFinalMessage)
    }

    func buildGrammarConstraint(schemaJSON: String?) throws -> GrammarConstraint<JSONGrammar>? {
        guard let schemaJSON, !schemaJSON.isEmpty else { return nil }
        let alphabet: TokenAlphabet
        if let cached = cachedAlphabet {
            alphabet = cached
        } else {
            let built = try tokenizer.makeTokenAlphabet()
            cachedAlphabet = built
            alphabet = built
        }
        return GrammarConstraint(grammar: try JSONGrammar(schema: schemaJSON), alphabet: alphabet)
    }
}

/// Convenience top-level alias for `BasaltEngineSession.GenerationRequest`.
public typealias ChatGenerationRequest = BasaltEngineSession.GenerationRequest
