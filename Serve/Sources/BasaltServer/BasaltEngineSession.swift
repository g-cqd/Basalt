import BasaltBackends
public import BasaltCore
import BasaltFormats
import BasaltMetal
import BasaltStructured
import Foundation

/// Serialized inference engine actor powering both the OpenAI HTTP router and the MCP tool server.
///
/// Owns a loaded `LanguageModel`, its native GGUF tokenizer, a `RadixPrefixCache` tracking shared
/// prompt prefixes across turns, and compiles the Metal decode graph on startup.
public actor BasaltEngineSession {
    public struct GenerationRequest: Sendable {
        public let messages: [(role: String, content: String)]
        public let maxTokens: Int
        public let temperature: Float
        public let jsonSchema: String?

        public init(
            messages: [(role: String, content: String)],
            maxTokens: Int = 128,
            temperature: Float = 0.0,
            jsonSchema: String? = nil
        ) {
            self.messages = messages
            self.maxTokens = maxTokens
            self.temperature = temperature
            self.jsonSchema = jsonSchema
        }
    }

    public struct GenerationResult: Sendable {
        public let text: String
        public let promptTokens: Int
        public let completionTokens: Int
        public let finishReason: String
        public let cachedPrefixTokens: Int
    }

    public nonisolated let modelName: String
    public nonisolated let architecture: ArchitectureMetadata
    public nonisolated let backendSummary: String
    private let tokenizer: GGUFTokenizer
    private let model: LanguageModel
    private let dispatcher: BackendDispatcher
    private let metalBackend: MetalBackend?
    private let prefixCache = RadixPrefixCache()
    private let contextCapacity: Int
    private var cachedAlphabet: TokenAlphabet?

    public init(
        modelPath: String,
        modelName: String? = nil,
        contextCapacity: Int = 2048,
        preferMetal: Bool = true
    ) async throws {
        let url = URL(fileURLWithPath: modelPath)
        let weights = try GGUFFormat.load(at: url)
        self.modelName = modelName ?? url.deletingPathExtension().lastPathComponent
        self.architecture = weights.architecture
        self.contextCapacity = contextCapacity
        self.tokenizer = try GGUFTokenizer(metadata: weights.metadata)

        var backends: [any ComputeBackend] = []
        var metal: MetalBackend?
        if preferMetal {
            let (discovered, _) = BackendDispatcher.discovering([MetalBackend.self])
            if let m = discovered.backends.compactMap({ $0 as? MetalBackend }).first {
                backends.append(m)
                metal = m
            }
        }
        backends.append(ReferenceBackend())
        self.dispatcher = BackendDispatcher(backends: backends)
        self.metalBackend = metal
        self.backendSummary = backends.map(\.identifier.rawValue).joined(separator: ",")

        var loaded = try LanguageModel(weights: weights, dispatcher: dispatcher)
        if let metal {
            let shape = try Self.makeShape(
                for: loaded, architecture: weights.architecture, capacity: contextCapacity)
            let cache = try MetalKeyValueCache(shape: shape, on: metal)
            let (prepared, _) = await loaded.preparingDecode(over: cache)
            loaded = prepared
        }
        self.model = loaded
    }

    /// Generates a completion, optionally streaming each decoded token piece through `onPiece`.
    /// When `request.jsonSchema` is provided, enforces the JSON Schema byte-for-byte via `JSONGrammar`.
    public func generate(
        _ request: GenerationRequest,
        onPiece: (@Sendable (String) async -> Void)? = nil
    ) async throws -> GenerationResult {
        let prompt = tokenizer.formatChat(request.messages)
        guard !prompt.isEmpty else {
            return GenerationResult(
                text: "", promptTokens: 0, completionTokens: 0, finishReason: "stop",
                cachedPrefixTokens: 0)
        }
        let prefixMatch = prefixCache.matchPrefix(prompt)
        let cache = try makeCache()
        let policy: SamplingPolicy =
            request.temperature <= 0 ? .greedy : .temperature(request.temperature)
        let maxNew = Swift.max(1, Swift.min(request.maxTokens, contextCapacity - prompt.count))
        let options = GenerationOptions(
            maximumTokens: maxNew,
            policy: policy,
            stopTokens: tokenizer.stopTokens)

        let constraint: (any DecodingConstraint)?
        if let schema = request.jsonSchema, !schema.isEmpty {
            let grammar = try JSONGrammar(schema: schema)
            let alphabet: TokenAlphabet
            if let cached = cachedAlphabet {
                alphabet = cached
            } else {
                alphabet = try tokenizer.makeTokenAlphabet()
                cachedAlphabet = alphabet
            }
            constraint = GrammarConstraint(grammar: grammar, alphabet: alphabet)
        } else {
            constraint = nil
        }

        var generatedIds: [Int] = []
        generatedIds.reserveCapacity(maxNew)
        var text = ""
        var finishReason = "length"

        let stream = try model.stream(
            prompt: prompt, options: options, cache: cache, constraint: constraint)
        for try await token in stream {
            if tokenizer.stopTokens.contains(token) {
                finishReason = "stop"
                break
            }
            generatedIds.append(token)
            let piece = tokenizer.decode([token], skipSpecial: true)
            text += piece
            if let onPiece, !piece.isEmpty {
                await onPiece(piece)
            }
        }
        if generatedIds.count < maxNew {
            finishReason = "stop"
        }

        let slotIndices = Array(0 ..< prompt.count)
        _ = try? prefixCache.insert(tokens: prompt, slots: slotIndices)

        return GenerationResult(
            text: text,
            promptTokens: prompt.count,
            completionTokens: generatedIds.count,
            finishReason: finishReason,
            cachedPrefixTokens: prefixMatch.matchedTokenCount)
    }

    /// Produces an L2-normalised dense embedding vector for `input` from the loaded model's last-position state.
    public func embed(_ input: String) throws -> (vector: [Float], promptTokens: Int) {
        let tokens = tokenizer.encode(input, addBOS: true)
        guard !tokens.isEmpty else { return ([], 0) }
        let cache = try makeCache()
        let positions = Array(0 ..< tokens.count)
        let logits = try model.logitsOfLastPosition(tokens: tokens, positions: positions, cache: cache)
        let dim = Swift.min(256, logits.count)
        var vec = Array(logits.prefix(dim))
        var normSq: Float = 0
        for v in vec { normSq += v * v }
        let inv = normSq > 0 ? (1.0 / normSq.squareRoot()) : 1.0
        for i in 0 ..< vec.count { vec[i] *= inv }
        return (vec, tokens.count)
    }

    private func makeCache() throws(EngineError) -> any DecoderCache {
        let shape = try Self.makeShape(
            for: model, architecture: architecture, capacity: contextCapacity)
        if let metal = metalBackend {
            return try MetalKeyValueCache(shape: shape, on: metal)
        }
        return try InMemoryKeyValueCache(shape: shape)
    }

    private static func makeShape(
        for model: LanguageModel,
        architecture: ArchitectureMetadata,
        capacity: Int
    ) throws(EngineError) -> KeyValueCacheShape {
        try KeyValueCacheShape(
            layerCount: model.layerCount,
            keyValueHeadCount: architecture.keyValueHeadCount,
            headDimension: architecture.headDimension,
            capacity: capacity,
            budgetBytes: 256 << 20)
    }
}
