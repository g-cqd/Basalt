import BasaltBackends
import BasaltCore
import BasaltFormats
import BasaltMetal
import BasaltStructured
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
    private let architecture: ArchitectureMetadata
    private let metalBackend: MetalBackend?
    private let dispatcher: BackendDispatcher
    private var model: BasaltCore.LanguageModel
    private var preparedDecode = false
    private var preparedSpeculativeWidths = false
    private var cachedAlphabet: TokenAlphabet?
    private let prefixCache = RadixPrefixCache()

    init(configuration: BasaltLanguageModel.Configuration) throws {
        self.configuration = configuration
        self.modelID = configuration.modelURL.deletingPathExtension().lastPathComponent
        let weights = try GGUFFormat.load(at: configuration.modelURL)
        self.architecture = weights.architecture
        self.tokenizer = try GGUFTokenizer(metadata: weights.metadata)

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
        self.model = try BasaltCore.LanguageModel(weights: weights, dispatcher: dispatcher)
    }

    func prewarm(transcript: Transcript) async throws {
        try await ensurePrepared()
        let messages = BasaltTranscriptCodec.renderMessages(
            transcript: transcript, tools: [], schema: nil)
        let prompt = tokenizer.formatChat(messages)
        if !prompt.isEmpty, prompt.count < configuration.contextCapacity {
            _ = try? prefixCache.insert(tokens: prompt, slots: Array(0 ..< prompt.count))
        }
    }

    func respond(
        to request: LanguageModelExecutorGenerationRequest,
        streamingInto channel: LanguageModelExecutorGenerationChannel
    ) async throws {
        try await ensurePrepared()

        let messages = BasaltTranscriptCodec.renderMessages(
            transcript: request.transcript,
            tools: request.enabledToolDefinitions,
            schema: request.schema)
        let prompt = tokenizer.formatChat(messages)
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
        let prefixMatch = prefixCache.matchPrefix(prompt)
        let t0 = ContinuousClock.now

        await emitOpeningMetadata(
            entryID: entryID, requestID: request.id,
            promptTokens: prompt.count, cachedTokens: prefixMatch.matchedTokenCount,
            channel: channel)

        let cache = try makeCache()
        let directStream = request.schema != nil || request.enabledToolDefinitions.isEmpty
        let ctx = DecodeContext(
            prompt: prompt, options: options, constraint: constraint,
            entryID: entryID, directStream: directStream, startedAt: t0)
        let output = try await runDecodeLoop(ctx, cache: cache, channel: channel)

        if !directStream || output.rawBuffer.contains("<think>") {
            try await emitParsedOutput(
                output.rawBuffer, entryID: entryID, tokenCount: output.generatedTokens,
                channel: channel)
        }

        await emitClosingMetrics(
            RunMetrics(
                entryID: entryID, startedAt: t0, firstTokenLatency: output.firstTokenLatency,
                promptTokens: prompt.count, cachedTokens: prefixMatch.matchedTokenCount,
                generatedTokens: output.generatedTokens),
            channel: channel)

        _ = try? prefixCache.insert(tokens: prompt, slots: Array(0 ..< prompt.count))
    }

    private func runDecodeLoop(
        _ ctx: DecodeContext,
        cache: any DecoderCache,
        channel: LanguageModelExecutorGenerationChannel
    ) async throws -> DecodeLoopOutput {
        var out = DecodeLoopOutput()
        // On greedy decoding (default for `@Generable` structured output and `--temperature 0`),
        // accelerate generation losslessly with `ZeroBandwidthSpeculativeDecoder` (GaaD + canonical BPE
        // encoder + SuffixDecoding) backed by `SkinnyGEMV.metal` — bit-for-bit identical tokens!
        if case .greedy = ctx.options.policy,
            let kvCache = cache as? any KeyValueCache,
            model.architecture.hybrid == nil || (cache is any RecurrentStateRewinding)
        {
            await ensureSpeculativePrefills(over: kvCache)
            let decoder = try ZeroBandwidthSpeculativeDecoder(target: model)
            let isHybrid = model.architecture.hybrid != nil
            let suffix = SuffixDrafter(
                minMatchLength: isHybrid ? 3 : 2, maxMatchLength: 16,
                lengthMultiplier: isHybrid ? 1.5 : 2.0)
            let encoder = self.tokenizer
            let result = try decoder.generateGreedy(
                prompt: ctx.prompt, maximumTokens: ctx.options.maximumTokens, cache: kvCache,
                suffixDrafter: suffix, grammarConstraint: ctx.constraint,
                grammarEncoder: { encoder.encode($0) }, maximumDraftLength: 7,
                stopTokens: ctx.options.stopTokens)
            out.firstTokenLatency = ContinuousClock.now - ctx.startedAt
            for token in result.tokens {
                if tokenizer.stopTokens.contains(token) { break }
                await appendEmittedToken(token, ctx: ctx, into: &out, channel: channel)
            }
            return out
        }

        let stream = try model.stream(
            prompt: ctx.prompt, options: ctx.options, cache: cache,
            constraint: ctx.constraint.map { $0 as any DecodingConstraint })
        for try await token in stream {
            if tokenizer.stopTokens.contains(token) { break }
            await appendEmittedToken(token, ctx: ctx, into: &out, channel: channel)
        }
        return out
    }

    private func appendEmittedToken(
        _ token: Int,
        ctx: DecodeContext,
        into out: inout DecodeLoopOutput,
        channel: LanguageModelExecutorGenerationChannel
    ) async {
        if out.firstTokenLatency == nil { out.firstTokenLatency = ContinuousClock.now - ctx.startedAt }
        out.generatedTokens += 1
        let piece = tokenizer.decode([token], skipSpecial: true)
        guard !piece.isEmpty else { return }
        out.rawBuffer += piece
        if ctx.directStream, !out.rawBuffer.contains("<think>") {
            await channel.send(
                .response(entryID: ctx.entryID, action: .appendText(piece, tokenCount: 1)))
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
                    output: .init(totalTokenCount: m.generatedTokens, reasoningTokenCount: 0))))
    }

    private func emitParsedOutput(
        _ raw: String,
        entryID: String,
        tokenCount: Int,
        channel: LanguageModelExecutorGenerationChannel
    ) async throws {
        let parsed = BasaltTranscriptCodec.parseOutput(raw)
        if let reasoning = parsed.reasoning, !reasoning.isEmpty {
            await channel.send(
                .reasoning(
                    entryID: UUID().uuidString,
                    action: .appendText(reasoning, tokenCount: Swift.max(1, reasoning.count / 4))))
        }
        if !parsed.toolCalls.isEmpty {
            let toolEntryID = UUID().uuidString
            for call in parsed.toolCalls {
                await channel.send(
                    .toolCalls(
                        entryID: toolEntryID,
                        action: .toolCall(
                            id: UUID().uuidString,
                            name: call.name,
                            action: .appendArguments(call.argumentsJSON, tokenCount: 1))))
            }
            return
        }
        if !parsed.visibleText.isEmpty {
            await channel.send(
                .response(
                    entryID: entryID,
                    action: .replaceTextSegment(parsed.visibleText, tokenCount: tokenCount)))
        }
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

    private func makeCache() throws(EngineError) -> any DecoderCache {
        let shape = try makeShape()
        if let metal = metalBackend {
            return try MetalKeyValueCache(shape: shape, on: metal)
        }
        return try InMemoryKeyValueCache(shape: shape)
    }

    private func makeShape() throws(EngineError) -> KeyValueCacheShape {
        try KeyValueCacheShape(
            layerCount: model.layerCount,
            keyValueHeadCount: architecture.keyValueHeadCount,
            headDimension: architecture.headDimension,
            capacity: configuration.contextCapacity,
            budgetBytes: configuration.cacheBudgetBytes)
    }
}

extension RuntimeActor {
    fileprivate struct DecodeContext {
        let prompt: [Int]
        let options: BasaltCore.GenerationOptions
        let constraint: GrammarConstraint<JSONGrammar>?
        let entryID: String
        let directStream: Bool
        let startedAt: ContinuousClock.Instant
    }

    fileprivate struct DecodeLoopOutput {
        var rawBuffer = ""
        var generatedTokens = 0
        var firstTokenLatency: Duration?
    }

    fileprivate struct RunMetrics {
        let entryID: String
        let startedAt: ContinuousClock.Instant
        let firstTokenLatency: Duration?
        let promptTokens: Int
        let cachedTokens: Int
        let generatedTokens: Int
    }
}
