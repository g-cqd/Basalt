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
    public nonisolated let slotCount: Int

    struct PrefixCacheSlot {
        let cache: any KeyValueCache
        var tokens: [Int] = []
        var lastUsed: UInt64 = 0
    }

    var model: LanguageModel
    var draftModel: LanguageModel?
    let embeddingModel: EmbeddingModel
    let metal: MetalBackend?
    let contextCapacity: Int
    let cacheBudgetBytes: Int
    var preparedSpeculativeWidths = false
    var cachedAlphabet: TokenAlphabet?

    /// Multi-slot LRU GPU/host KV prefix-cache pool (`--slots N`): retains up to `slotCount`
    /// independent warm conversations/agent prefixes simultaneously so interleaved requests
    /// skip re-prefilling without evicting each other!
    var slots: [PrefixCacheSlot] = []
    var slotTick: UInt64 = 0
    var reusableDraftCache: (any KeyValueCache)?

    public init(
        modelPath: String,
        modelName: String? = nil,
        draftModelPath: String? = nil,
        contextCapacity: Int = 4096,
        cacheBudgetBytes: Int = 2 * 1024 * 1024 * 1024,
        kvCachePrecision: KVCachePrecision = .float16,
        slotCount: Int = 4
    ) async throws {
        try await self.init(
            modelURL: URL(fileURLWithPath: modelPath),
            modelName: modelName,
            draftModelURL: draftModelPath.map { URL(fileURLWithPath: $0) },
            contextCapacity: contextCapacity,
            cacheBudgetBytes: cacheBudgetBytes,
            kvCachePrecision: kvCachePrecision,
            slotCount: slotCount)
    }

    public init(
        modelURL: URL,
        modelName: String? = nil,
        draftModelURL: URL? = nil,
        contextCapacity: Int = 4096,
        cacheBudgetBytes: Int = 2 * 1024 * 1024 * 1024,
        kvCachePrecision: KVCachePrecision = .float16,
        slotCount: Int = 4
    ) async throws {
        self.modelURL = modelURL
        self.modelName = modelName ?? modelURL.deletingPathExtension().lastPathComponent
        self.contextCapacity = contextCapacity
        self.cacheBudgetBytes = cacheBudgetBytes
        self.kvCachePrecision = kvCachePrecision
        self.slotCount = Swift.max(1, slotCount)

        let loader = ModelLoader(formats: [GGUFFormat.self, MLXFormat.self])
        let weights = try loader.load(at: modelURL)
        self.architecture = weights.architecture
        self.tokenizer = try GGUFTokenizer(metadata: weights.metadata)

        var backends: [any ComputeBackend] = [ReferenceBackend()]
        var backendNames = ["reference"]
        var detectedMetal: MetalBackend?
        if let m = MetalBackend.probe(calibration: .appleM1).backend as? MetalBackend {
            backends.append(m)
            backendNames.append("metal(\(m.identifier.rawValue))")
            detectedMetal = m
        }
        if let acc = AccelerateBackend.probe(calibration: .appleM1).backend {
            backends.append(acc)
            backendNames.append("accelerate")
        }
        self.metal = detectedMetal
        self.backendSummary = backendNames.joined(separator: ", ")

        let dispatcher = BackendDispatcher(backends: backends)
        var lm = try LanguageModel(weights: weights, dispatcher: dispatcher)
        self.embeddingModel = try EmbeddingModel(
            weights: weights, dispatcher: dispatcher,
            configuration: EmbeddingConfiguration(
                isBidirectional: false, pooling: .lastToken, l2Normalise: true))

        if let detectedMetal {
            let probeShape = try Self.makeShape(
                architecture: weights.architecture, layerCount: lm.layerCount,
                capacity: contextCapacity, precision: kvCachePrecision,
                budgetBytes: cacheBudgetBytes)
            let probeCache = try MetalKeyValueCache(shape: probeShape, on: detectedMetal)
            let (prepared, _) = await lm.preparingDecode(over: probeCache)
            lm = prepared
            self.slots = [PrefixCacheSlot(cache: probeCache)]
        }
        self.model = lm

        if let draftModelURL {
            let draftWeights = try loader.load(at: draftModelURL)
            var dm = try LanguageModel(weights: draftWeights, dispatcher: dispatcher)
            if let detectedMetal {
                let dShape = try Self.makeShape(
                    architecture: draftWeights.architecture, layerCount: dm.layerCount,
                    capacity: contextCapacity, precision: .float16,
                    budgetBytes: cacheBudgetBytes / 2)
                let dCache = try MetalKeyValueCache(shape: dShape, on: detectedMetal)
                let (preparedDraft, _) = await dm.preparingDecode(over: dCache)
                dm = preparedDraft
                self.reusableDraftCache = dCache
            }
            self.draftModel = dm
            self.draftModelName = draftModelURL.deletingPathExtension().lastPathComponent
        } else {
            self.draftModel = nil
            self.draftModelName = nil
        }
    }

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
        public let speculate: Bool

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
            speculate: Bool = true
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
            self.speculate = speculate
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
            finishReason: finishReason, durationSeconds: sec)
    }

    /// Streams verified text pieces live token-by-token while maintaining GPU KV-cache prefix reuse.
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
        return tokenizer.formatChat(turns)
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

    func buildGenerationOptions(for request: GenerationRequest) -> GenerationOptions {
        let policy: SamplingPolicy =
            request.temperature <= 0
            ? .greedy
            : .configured(
                SamplingConfiguration(
                    temperature: request.temperature, topK: request.topK, topP: request.topP,
                    minP: request.minP, typicalP: request.typicalP, topNSigma: request.topNSigma))
        let penalties = RepetitionPenalties(
            repetition: request.repetitionPenalty,
            frequency: request.frequencyPenalty,
            presence: request.presencePenalty)
        let dry =
            request.dryMultiplier > 0
            ? DRYPenalty(
                multiplier: request.dryMultiplier, base: request.dryBase,
                allowedLength: request.dryAllowedLength)
            : .none
        let bias = request.logitBias.isEmpty ? LogitBias.none : LogitBias(request.logitBias)
        return GenerationOptions(
            maximumTokens: request.maxTokens, policy: policy, penalties: penalties,
            seed: request.seed, stopTokens: tokenizer.stopTokens, logitBias: bias, dry: dry)
    }

    func isGreedyUnmodified(_ options: GenerationOptions) -> Bool {
        guard case .greedy = options.policy else { return false }
        return !options.penalties.isActive && !options.logitBias.isActive && !options.dry.isActive
    }

    static func processEmittedToken(
        _ token: Int,
        tokenizer: GGUFTokenizer,
        stopStrings: [String],
        rawAccumulated: inout String,
        emittedTokens: inout [Int]
    ) -> (keepGoing: Bool, piece: String) {
        let piece = tokenizer.decode([token], skipSpecial: true)
        emittedTokens.append(token)
        guard !piece.isEmpty else { return (true, "") }
        let previousLen = rawAccumulated.count
        rawAccumulated += piece
        for stop in stopStrings where !stop.isEmpty {
            if let range = rawAccumulated.range(of: stop) {
                let prefix = String(rawAccumulated[..<range.lowerBound])
                let delta = prefix.count > previousLen ? String(prefix.dropFirst(previousLen)) : ""
                rawAccumulated = prefix
                return (false, delta)
            }
        }
        return (true, piece)
    }

    func ensureSpeculativePrefills(over cache: any KeyValueCache) async {
        guard !preparedSpeculativeWidths, metal != nil else { return }
        preparedSpeculativeWidths = true
        let (prepared, _) = await model.preparingPrefill(widths: [2, 3, 4, 5, 6, 7, 8], over: cache)
        model = prepared
    }

    func prepareSlotForPrefix(
        _ prompt: [Int]
    ) throws(EngineError) -> (slotIndex: Int, cache: any KeyValueCache, reusedPrefixCount: Int) {
        slotTick &+= 1
        // 1. Search warm slots for the longest shared prompt prefix (attention-only models).
        //    When a slot only matches a trivial boilerplate prefix (< 1/3 of the slot's cached tokens and
        //    we still have capacity to allocate a dedicated slot for this new conversation), allocate a fresh
        //    slot instead of overwriting the existing warm conversation!
        if model.architecture.hybrid == nil, prompt.count > 1 {
            var bestIdx: Int?
            var bestLen = 0
            for idx in slots.indices {
                let common = Self.commonPrefixLength(slots[idx].tokens, prompt)
                if common > bestLen {
                    bestLen = common
                    bestIdx = idx
                }
            }
            if let idx = bestIdx, bestLen > 0 {
                let slotTotal = Swift.max(slots[idx].tokens.count, 1)
                let meaningfulMatch =
                    slots.count >= slotCount || bestLen * 3 >= slotTotal || bestLen >= 16
                if meaningfulMatch {
                    let cache = slots[idx].cache
                    if Self.truncateCache(cache, layerCount: model.layerCount, to: bestLen) {
                        slots[idx].tokens = Array(slots[idx].tokens.prefix(bestLen))
                        slots[idx].lastUsed = slotTick
                        return (idx, cache, bestLen)
                    }
                    cache.reset()
                    slots[idx].tokens.removeAll(keepingCapacity: true)
                    slots[idx].lastUsed = slotTick
                    return (idx, cache, 0)
                }
            }
        }

        // 2. No warm prefix matched: prefer an empty slot, else allocate a new slot up to `slotCount`,
        //    else evict the least-recently-used slot.
        if let emptyIdx = slots.firstIndex(where: { $0.tokens.isEmpty }) {
            let cache = slots[emptyIdx].cache
            cache.reset()
            slots[emptyIdx].lastUsed = slotTick
            return (emptyIdx, cache, 0)
        }
        if slots.count < slotCount {
            let created = try makeCache()
            slots.append(PrefixCacheSlot(cache: created, tokens: [], lastUsed: slotTick))
            return (slots.count - 1, created, 0)
        }
        let lruIdx = slots.indices.min(by: { slots[$0].lastUsed < slots[$1].lastUsed }) ?? 0
        let cache = slots[lruIdx].cache
        cache.reset()
        slots[lruIdx].tokens.removeAll(keepingCapacity: true)
        slots[lruIdx].lastUsed = slotTick
        return (lruIdx, cache, 0)
    }

    func recordResidentSequence(
        slotIndex: Int, prompt: [Int], emitted: [Int], cache: any KeyValueCache
    ) {
        guard slotIndex < slots.count else { return }
        guard model.architecture.hybrid == nil, model.layerCount > 0 else {
            slots[slotIndex].tokens.removeAll(keepingCapacity: true)
            return
        }
        let resident = cache.length(ofLayer: 0)
        let full = prompt + emitted
        slots[slotIndex].tokens = Array(full.prefix(Swift.min(resident, full.count)))
        slots[slotIndex].lastUsed = slotTick
    }

    private static func commonPrefixLength(_ cached: [Int], _ prompt: [Int]) -> Int {
        let limit = Swift.min(cached.count, prompt.count - 1)
        var common = 0
        while common < limit, cached[common] == prompt[common] { common += 1 }
        return common
    }

    private static func truncateCache(
        _ cache: any KeyValueCache, layerCount: Int, to length: Int
    ) -> Bool {
        do {
            for layer in 0 ..< layerCount {
                let resident = cache.length(ofLayer: layer)
                guard resident >= length else { return false }
                if resident > length { try cache.truncate(toLength: length, layer: layer) }
            }
            return true
        } catch {
            return false
        }
    }

    func makeCache() throws(EngineError) -> any KeyValueCache {
        let shape = try Self.makeShape(
            architecture: architecture, layerCount: model.layerCount,
            capacity: contextCapacity, precision: kvCachePrecision,
            budgetBytes: cacheBudgetBytes)
        if let metal { return try MetalKeyValueCache(shape: shape, on: metal) }
        return try InMemoryKeyValueCache(shape: shape)
    }

    func makeOrReuseDraftCache(for draft: LanguageModel) throws(EngineError) -> any KeyValueCache {
        if let existing = reusableDraftCache {
            existing.reset()
            return existing
        }
        let shape = try Self.makeShape(
            architecture: draft.architecture, layerCount: draft.layerCount,
            capacity: contextCapacity, precision: .float16,
            budgetBytes: cacheBudgetBytes / 2)
        let created: any KeyValueCache =
            if let metal {
                try MetalKeyValueCache(shape: shape, on: metal)
            } else {
                try InMemoryKeyValueCache(shape: shape)
            }
        reusableDraftCache = created
        return created
    }

    static func makeShape(
        architecture: ArchitectureMetadata,
        layerCount: Int,
        capacity: Int,
        precision: KVCachePrecision,
        budgetBytes: Int
    ) throws(EngineError) -> KeyValueCacheShape {
        let effectiveStorage: QuantisationScheme =
            architecture.hybrid != nil ? .none(.float16) : precision.storage
        return try KeyValueCacheShape(
            layerCount: layerCount,
            keyValueHeadCount: architecture.keyValueHeadCount,
            headDimension: architecture.headDimension,
            capacity: capacity,
            storage: effectiveStorage,
            eviction: .refuse,
            budgetBytes: budgetBytes)
    }
}
