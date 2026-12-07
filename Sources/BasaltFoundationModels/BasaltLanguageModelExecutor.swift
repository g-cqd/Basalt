import BasaltBackends
import BasaltCore
import BasaltFormats
import BasaltMetal
import BasaltStructured
import BasaltText
import Foundation
public import FoundationModels

/// `FoundationModels.LanguageModelExecutor` implementation running GGUF checkpoints locally on Apple
/// Silicon through Basalt (`MetalBackend` + `CompiledDecoder` + `JSONGrammar` constrained decoding +
/// `RadixPrefixCache` prefix tracking).
public final class BasaltLanguageModelExecutor: FoundationModels.LanguageModelExecutor, Sendable {
    public typealias Configuration = BasaltLanguageModel.Configuration
    public typealias Model = BasaltLanguageModel

    private let runtime: RuntimeActor

    public init(configuration: Configuration) throws {
        self.runtime = try RuntimeActor(configuration: configuration)
    }

    public func prewarm(model: BasaltLanguageModel, transcript: Transcript) {
        let runtime = self.runtime
        Task {
            try? await runtime.prewarm(transcript: transcript)
        }
    }

    public nonisolated(nonsending) func respond(
        to request: LanguageModelExecutorGenerationRequest,
        model: BasaltLanguageModel,
        streamingInto channel: LanguageModelExecutorGenerationChannel
    ) async throws {
        try await runtime.respond(to: request, streamingInto: channel)
    }
}

/// Serialized engine owner inside `BasaltLanguageModelExecutor`.
/// Keeps the loaded `BasaltCore.LanguageModel`, compiled Metal decode graph, `GGUFTokenizer`,
/// `TokenAlphabet` (lazily built on first `@Generable` schema request), and `RadixPrefixCache`.
private actor RuntimeActor {
    private let configuration: BasaltLanguageModel.Configuration
    private let modelID: String
    private let tokenizer: GGUFTokenizer
    /// The model's own template where it renders, and its reasoning format.
    private let promptFormat: ModelPromptFormat
    private let architecture: ArchitectureMetadata
    private let metalBackend: MetalBackend?
    private let dispatcher: BackendDispatcher
    private var model: BasaltCore.LanguageModel
    private var preparedDecode = false
    private var preparedSpeculativeWidths = false
    private var cachedAlphabet: TokenAlphabet?
    private let prefixCache = RadixPrefixCache()
    /// Reusable GPU/host KV cache kept across turns so shared prompt prefixes (system instructions,
    /// tool definitions, prior conversation turns) truncate and skip re-prefilling!
    private var reusableCache: (any KeyValueCache)?
    private var cachedTokens: [Int] = []

    init(configuration: BasaltLanguageModel.Configuration) throws {
        self.configuration = configuration
        self.modelID = configuration.modelURL.deletingPathExtension().lastPathComponent
        let loader = ModelLoader(formats: [GGUFFormat.self, MLXFormat.self])
        let weights = try loader.load(at: configuration.modelURL)
        // Before any backend reads a weight, so the GPU wires the pages already locked rather than counting them twice.
        if configuration.lockWeights { try weights.lockResident() }
        self.architecture = weights.architecture
        let tokenizer = try GGUFTokenizer(weights: weights)
        self.tokenizer = tokenizer
        self.promptFormat = ModelPromptFormat(weights: weights, tokenizer: tokenizer)

        var backends: [any ComputeBackend] = []
        var metal: MetalBackend?
        if configuration.preferMetal {
            let (discovered, _) = BackendDispatcher.discovering([MetalBackend.self])
            if let m = discovered.backends.compactMap({ $0 as? MetalBackend }).first {
                backends.append(m)
                metal = m
            }
        }
        backends.append(ReferenceBackend())
        self.dispatcher = BackendDispatcher(backends: backends)
        self.metalBackend = metal
        self.model = try BasaltCore.LanguageModel(
            weights: weights, dispatcher: dispatcher, allowLayerVariation: true)
    }

    func prewarm(transcript: Transcript) async throws {
        try await ensurePrepared()
        let prompt = promptTokens(transcript: transcript, tools: [], schema: nil)
        if !prompt.isEmpty, prompt.count < configuration.contextCapacity {
            _ = try? prefixCache.insert(tokens: prompt, slots: Array(0 ..< prompt.count))
        }
    }

    func respond(
        to request: LanguageModelExecutorGenerationRequest,
        streamingInto channel: LanguageModelExecutorGenerationChannel
    ) async throws {
        try await ensurePrepared()

        let prompt = promptTokens(
            transcript: request.transcript, tools: request.enabledToolDefinitions, schema: request.schema)
        let capacity = configuration.contextCapacity
        if prompt.count >= capacity {
            throw LanguageModelError.contextSizeExceeded(
                .init(
                    contextSize: capacity,
                    tokenCount: prompt.count,
                    debugDescription: "Prompt (\(prompt.count) tokens) exceeds Basalt context capacity (\(capacity))."))
        }

        let constraint = try buildConstraint(for: request.schema)
        let availableTokens = Swift.max(1, capacity - prompt.count)
        let options = BasaltTranscriptCodec.mapOptions(
            request.generationOptions,
            defaultMaxTokens: Swift.min(512, availableTokens),
            stopTokens: tokenizer.stopTokens)

        let entryID = UUID().uuidString
        let t0 = ContinuousClock.now
        let (cache, reusedPrefix) = try prepareCacheForPrefix(prompt)
        let prefixMatch = prefixCache.matchPrefix(prompt)
        let reportedCached = Swift.max(reusedPrefix, prefixMatch.matchedTokenCount)

        await emitOpeningMetadata(
            entryID: entryID, requestID: request.id,
            promptTokens: prompt.count, cachedTokens: reportedCached,
            channel: channel)

        let directStream = request.schema != nil || request.enabledToolDefinitions.isEmpty
        let ctx = DecodeContext(
            prompt: prompt, options: options, constraint: constraint,
            entryID: entryID, directStream: directStream, startedAt: t0,
            reusedPrefixCount: reusedPrefix)
        var output = DecodeLoopOutput(splitter: splitter(schema: request.schema))
        try await runDecodeLoop(ctx, cache: cache, into: &output, channel: channel)
        await release(output.finishSplitting(), ctx: ctx, into: &output, channel: channel)

        if !directStream {
            await emitParsedOutput(
                output.answer, tools: request.enabledToolDefinitions, entryID: entryID,
                tokenCount: output.generatedTokens, channel: channel)
        }

        await emitClosingMetrics(
            RunMetrics(
                entryID: entryID, startedAt: t0, firstTokenLatency: output.firstTokenLatency,
                promptTokens: prompt.count, cachedTokens: reportedCached,
                generatedTokens: output.generatedTokens, reasoningTokens: output.reasoningTokens),
            channel: channel)

        _ = try? prefixCache.insert(tokens: prompt, slots: Array(0 ..< prompt.count))
    }

    private func runDecodeLoop(
        _ ctx: DecodeContext,
        cache: any KeyValueCache,
        into out: inout DecodeLoopOutput,
        channel: LanguageModelExecutorGenerationChannel
    ) async throws {
        // On greedy decoding (default for `@Generable` structured output and `--temperature 0`),
        // stream verified batches live via `AsyncThrowingStream` backed by `ZeroBandwidthSpeculativeDecoder`
        // (GaaD + canonical BPE encoder + SuffixDecoding + `SkinnyGEMV.metal`) + real KV prefix reuse!
        if case .greedy = ctx.options.policy,
            model.architecture.hybrid == nil || (cache is any RecurrentStateRewinding)
        {
            await ensureSpeculativePrefills(over: cache)
            let decoder = try ZeroBandwidthSpeculativeDecoder(target: model)
            let isHybrid = model.architecture.hybrid != nil
            let suffix = SuffixDrafter(
                minMatchLength: isHybrid ? 3 : 2, maxMatchLength: 16,
                lengthMultiplier: isHybrid ? 1.5 : 2.0)
            let encoder = self.tokenizer
            let specOptions = ZeroBandwidthSpeculativeDecoder.Options(
                maximumTokens: ctx.options.maximumTokens,
                cachedPrefixCount: ctx.reusedPrefixCount,
                suffixDrafter: suffix,
                grammarConstraint: ctx.constraint,
                grammarEncoder: { encoder.encode($0) },
                maximumDraftLength: 7,
                stopTokens: ctx.options.stopTokens)
            let tokenStream = AsyncThrowingStream<Int, any Error> { continuation in
                Task.detached(priority: .userInitiated) {
                    do {
                        _ = try decoder.generateGreedy(
                            prompt: ctx.prompt, cache: cache, options: specOptions
                        ) { token in
                            continuation.yield(token)
                            return !Task.isCancelled
                        }
                        continuation.finish()
                    } catch {
                        continuation.finish(throwing: error)
                    }
                }
            }
            var emittedTokens: [Int] = []
            for try await token in tokenStream {
                if tokenizer.stopTokens.contains(token) { break }
                emittedTokens.append(token)
                await appendEmittedToken(token, ctx: ctx, into: &out, channel: channel)
            }
            recordResidentSequence(prompt: ctx.prompt, emitted: emittedTokens, cache: cache)
            return
        }

        // Non-greedy path: if a prefix was reused, reset because `model.stream` prefills from 0.
        if ctx.reusedPrefixCount > 0 { cache.reset() }
        let stream = try model.stream(
            prompt: ctx.prompt, options: ctx.options, cache: cache,
            constraint: ctx.constraint.map { $0 as any DecodingConstraint })
        var emittedTokens: [Int] = []
        for try await token in stream {
            if tokenizer.stopTokens.contains(token) { break }
            emittedTokens.append(token)
            await appendEmittedToken(token, ctx: ctx, into: &out, channel: channel)
        }
        recordResidentSequence(prompt: ctx.prompt, emitted: emittedTokens, cache: cache)
    }

    private func appendEmittedToken(
        _ token: Int,
        ctx: DecodeContext,
        into out: inout DecodeLoopOutput,
        channel: LanguageModelExecutorGenerationChannel
    ) async {
        if out.firstTokenLatency == nil { out.firstTokenLatency = ContinuousClock.now - ctx.startedAt }
        out.generatedTokens += 1
        // Bytes, not per-token strings: a character split across tokens (most emoji, much CJK) decodes only once
        // its last byte arrives.
        out.pendingBytes += tokenizer.tokenBytes(of: token, skipSpecial: true)
        let boundary = TokenStreamDecoder.completePrefixLength(of: out.pendingBytes)
        var piece = String(decoding: out.pendingBytes[..<boundary], as: UTF8.self)
        out.pendingBytes.removeFirst(boundary)
        // SentencePiece's word-initial space, dropped once at the start of the output — not from every token.
        if !out.decodedAny, !piece.isEmpty {
            out.decodedAny = true
            if tokenizer.stripsLeadingSpaceOnDecode, piece.hasPrefix(" ") { piece.removeFirst() }
        }
        await release(out.split(piece), ctx: ctx, into: &out, channel: channel)
    }

    /// Streams a split piece: reasoning as it comes, the answer as it comes where nothing holds it back for parsing.
    private func release(
        _ delta: ReasoningSplitter.Delta, ctx: DecodeContext, into out: inout DecodeLoopOutput,
        channel: LanguageModelExecutorGenerationChannel
    ) async {
        if !delta.reasoning.isEmpty {
            await channel.send(
                .reasoning(entryID: out.reasoningEntryID, action: .appendText(delta.reasoning, tokenCount: 1)))
        }
        guard !delta.content.isEmpty else { return }
        out.answer += delta.content
        if ctx.directStream {
            await channel.send(.response(entryID: ctx.entryID, action: .appendText(delta.content, tokenCount: 1)))
        }
    }

    private func emitOpeningMetadata(
        entryID: String, requestID: UUID, promptTokens: Int, cachedTokens: Int,
        channel: LanguageModelExecutorGenerationChannel
    ) async {
        await channel.send(
            .response(
                entryID: entryID,
                action: .updateMetadata([
                    "modelID": modelID,
                    "requestID": requestID.uuidString,
                    "engine": "Basalt"
                ])))
        await channel.send(
            .response(
                entryID: entryID,
                action: .updateUsage(
                    input: .init(totalTokenCount: promptTokens, cachedTokenCount: cachedTokens),
                    output: .init(totalTokenCount: 0, reasoningTokenCount: 0))))
    }

    private func emitClosingMetrics(
        _ m: RunMetrics,
        channel: LanguageModelExecutorGenerationChannel
    ) async {
        let elapsed = ContinuousClock.now - m.startedAt
        let seconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18
        let tokPerSec = seconds > 0 ? Double(m.generatedTokens) / seconds : 0
        let ttftMs =
            m.firstTokenLatency.map {
                Double($0.components.seconds) * 1000.0 + Double($0.components.attoseconds) * 1e-15
            } ?? 0
        await channel.send(
            .response(
                entryID: m.entryID,
                action: .updateMetadata([
                    "tokensPerSecond": tokPerSec,
                    "timeToFirstTokenMs": ttftMs
                ])))
        await channel.send(
            .response(
                entryID: m.entryID,
                action: .updateUsage(
                    input: .init(totalTokenCount: m.promptTokens, cachedTokenCount: m.cachedTokens),
                    output: .init(totalTokenCount: m.generatedTokens, reasoningTokenCount: m.reasoningTokens))))
    }

    private func ensurePrepared() async throws {
        guard !preparedDecode else { return }
        preparedDecode = true
        if let metal = metalBackend {
            let cache = try MetalKeyValueCache(shape: try makeShape(), on: metal)
            let (prepared, _) = await model.preparingDecode(over: cache)
            model = prepared
        }
    }

    private func ensureSpeculativePrefills(over cache: any KeyValueCache) async {
        guard !preparedSpeculativeWidths, metalBackend != nil else { return }
        preparedSpeculativeWidths = true
        let (prepared, _) = await model.preparingPrefill(widths: [2, 3, 4, 5, 6, 7, 8], over: cache)
        model = prepared
    }

    private func buildConstraint(
        for schema: GenerationSchema?
    ) throws -> GrammarConstraint<JSONGrammar>? {
        guard let schema else { return nil }
        guard let schemaJSON = BasaltTranscriptCodec.encodeSchemaJSON(schema) else {
            throw LanguageModelError.unsupportedGenerationGuide(
                .init(
                    schemaName: schema.name,
                    debugDescription: "Could not encode GenerationSchema to JSON Schema."))
        }
        let grammar: JSONGrammar
        do {
            grammar = try JSONGrammar(schema: schemaJSON)
        } catch {
            throw LanguageModelError.unsupportedGenerationGuide(
                .init(
                    schemaName: schema.name,
                    debugDescription: "Basalt JSONGrammar could not compile GenerationSchema: \(error)"))
        }
        let alphabet: TokenAlphabet
        if let cached = cachedAlphabet {
            alphabet = cached
        } else {
            alphabet = try tokenizer.makeTokenAlphabet()
            cachedAlphabet = alphabet
        }
        return GrammarConstraint(grammar: grammar, alphabet: alphabet)
    }
}

extension RuntimeActor {
    fileprivate func makeCache() throws(EngineError) -> any KeyValueCache {
        let shape = try makeShape()
        if let metal = metalBackend { return try MetalKeyValueCache(shape: shape, on: metal) }
        return try InMemoryKeyValueCache(shape: shape)
    }

    fileprivate func makeShape() throws(EngineError) -> KeyValueCacheShape {
        try KeyValueCacheShape(
            architecture: architecture,
            capacity: configuration.contextCapacity,
            budgetBytes: configuration.cacheBudgetBytes,
            support: model.support)
    }

    fileprivate func prepareCacheForPrefix(
        _ prompt: [Int]
    ) throws(EngineError) -> (cache: any KeyValueCache, reusedPrefixCount: Int) {
        let cache: any KeyValueCache
        if let existing = reusableCache {
            cache = existing
        } else {
            let created = try makeCache()
            reusableCache = created
            cache = created
        }
        guard model.architecture.hybrid == nil, !cachedTokens.isEmpty, prompt.count > 1 else {
            cache.reset()
            cachedTokens.removeAll(keepingCapacity: true)
            return (cache, 0)
        }
        var common = 0
        let limit = Swift.min(cachedTokens.count, prompt.count - 1)
        while common < limit, cachedTokens[common] == prompt[common] { common += 1 }
        guard common > 0 else {
            cache.reset()
            cachedTokens.removeAll(keepingCapacity: true)
            return (cache, 0)
        }
        do {
            for layer in 0 ..< cache.layerCount {
                let resident = cache.length(ofLayer: layer)
                guard resident >= common else {
                    cache.reset()
                    cachedTokens.removeAll(keepingCapacity: true)
                    return (cache, 0)
                }
                if resident > common { try cache.truncate(toLength: common, layer: layer) }
            }
            cachedTokens = Array(cachedTokens.prefix(common))
            return (cache, common)
        } catch {
            cache.reset()
            cachedTokens.removeAll(keepingCapacity: true)
            return (cache, 0)
        }
    }

    fileprivate func recordResidentSequence(
        prompt: [Int], emitted: [Int], cache: any KeyValueCache
    ) {
        guard model.architecture.hybrid == nil, model.layerCount > 0 else {
            cachedTokens.removeAll(keepingCapacity: true)
            return
        }
        let resident = cache.length(ofLayer: 0)
        let full = prompt + emitted
        cachedTokens = Array(full.prefix(Swift.min(resident, full.count)))
    }

    fileprivate struct DecodeContext {
        let prompt: [Int]
        let options: BasaltCore.GenerationOptions
        let constraint: GrammarConstraint<JSONGrammar>?
        let entryID: String
        let directStream: Bool
        let startedAt: ContinuousClock.Instant
        let reusedPrefixCount: Int
    }

    fileprivate struct DecodeLoopOutput {
        /// Separates the reasoning from the answer as it streams; `nil` for a model that does not reason.
        var splitter: ReasoningSplitter?
        /// The answer so far, without the reasoning.
        var answer = ""
        var reasoningTokens = 0
        let reasoningEntryID = UUID().uuidString
        var generatedTokens = 0
        var firstTokenLatency: Duration?
        /// Decoded bytes not yet a complete character.
        var pendingBytes: [UInt8] = []
        /// Whether any text has been decoded yet.
        var decodedAny = false

        init(splitter: ReasoningSplitter?) { self.splitter = splitter }

        /// `piece` split, counting it as a reasoning token when it belongs to the block.
        mutating func split(_ piece: String) -> ReasoningSplitter.Delta {
            guard var splitter else { return ReasoningSplitter.Delta(content: piece) }
            let before = splitter.phase
            let delta = piece.isEmpty ? ReasoningSplitter.Delta() : splitter.feed(piece)
            if before == .reasoning || splitter.phase == .reasoning { reasoningTokens += 1 }
            self.splitter = splitter
            return delta
        }

        /// What the splitter and the UTF-8 buffer still hold at the end of the output.
        mutating func finishSplitting() -> ReasoningSplitter.Delta {
            let tail = String(decoding: pendingBytes, as: UTF8.self)
            pendingBytes = []
            guard var splitter else { return ReasoningSplitter.Delta(content: tail) }
            var delta = tail.isEmpty ? ReasoningSplitter.Delta() : splitter.feed(tail)
            let rest = splitter.finish()
            delta.reasoning += rest.reasoning
            delta.content += rest.content
            self.splitter = splitter
            return delta
        }
    }

    fileprivate struct RunMetrics {
        let entryID: String
        let startedAt: ContinuousClock.Instant
        let firstTokenLatency: Duration?
        let promptTokens: Int
        let cachedTokens: Int
        let generatedTokens: Int
        let reasoningTokens: Int
    }
}

/// The model's own prompt format, reasoning split and tool-call parsing.
extension RuntimeActor {
    private func emitParsedOutput(
        _ answer: String, tools: [Transcript.ToolDefinition], entryID: String, tokenCount: Int,
        channel: LanguageModelExecutorGenerationChannel
    ) async {
        let parsed = BasaltTranscriptCodec.parseAnswer(answer, tools: tools)
        if !parsed.toolCalls.isEmpty {
            let toolEntryID = UUID().uuidString
            for call in parsed.toolCalls {
                await channel.send(
                    .toolCalls(
                        entryID: toolEntryID,
                        action: .toolCall(
                            id: UUID().uuidString, name: call.name,
                            action: .appendArguments(call.arguments, tokenCount: 1))))
            }
            return
        }
        if !parsed.visibleText.isEmpty {
            await channel.send(
                .response(
                    entryID: entryID, action: .replaceTextSegment(parsed.visibleText, tokenCount: tokenCount)))
        }
    }

    /// The transcript's prompt: the model's own template where it renders, the hand-written framing where not.
    private func promptTokens(
        transcript: Transcript, tools: [Transcript.ToolDefinition], schema: GenerationSchema?
    ) -> [Int] {
        let conversation = BasaltTranscriptCodec.conversation(
            transcript: transcript, tools: tools, schema: schema,
            templateReadsTools: promptFormat.template?.readsTools == true)
        let thinking = thinking(schema: schema)
        if let ids = promptFormat.promptTokens(
            turns: conversation.turns, tools: conversation.tools, thinking: thinking)
        {
            return ids
        }
        return tokenizer.formatChat(
            conversation.turns.map { $0.framed(reasoning: promptFormat.reasoning) },
            reasoning: promptFormat.reasoning, thinking: thinking ?? true)
    }

    /// `enable_thinking`: off for a schema, whose constraint applies from the first token; else the configuration's.
    private func thinking(schema: GenerationSchema?) -> Bool? {
        guard promptFormat.reasoning != nil else { return nil }
        return schema != nil ? false : configuration.thinking
    }

    /// The splitter for a response: inside the block from the first token when the prompt opened it.
    private func splitter(schema: GenerationSchema?) -> ReasoningSplitter? {
        guard let format = promptFormat.reasoning else { return nil }
        let thinks = thinking(schema: schema) ?? true
        return ReasoningSplitter(format: format, startsInsideReasoning: thinks && format.opensInPrompt)
    }
}
