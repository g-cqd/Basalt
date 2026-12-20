#if canImport(FoundationModels, _version: 2)
    import BasaltCore
    import BasaltEngine
    import BasaltStructured
    import Foundation
    public import FoundationModels

    /// `FoundationModels.LanguageModelExecutor` backed directly by `BasaltEngineSession`.
    @available(macOS 27.0, *)
    public final class BasaltLanguageModelExecutor: FoundationModels.LanguageModelExecutor, Sendable {
        public typealias Configuration = BasaltLanguageModel.Configuration
        public typealias Model = BasaltLanguageModel

        private let runtime: SessionRuntime

        public init(configuration: Configuration) throws {
            guard FileManager.default.fileExists(atPath: configuration.modelURL.path) else {
                throw CocoaError(.fileNoSuchFile, userInfo: [NSFilePathErrorKey: configuration.modelURL.path])
            }
            self.runtime = SessionRuntime(configuration: configuration)
        }

        public func prewarm(model: BasaltLanguageModel, transcript: Transcript) {
            let runtime = self.runtime
            Task { _ = try? await runtime.session() }
        }

        public nonisolated(nonsending) func respond(
            to request: LanguageModelExecutorGenerationRequest,
            model: BasaltLanguageModel,
            streamingInto channel: LanguageModelExecutorGenerationChannel
        ) async throws {
            try await runtime.respond(to: request, streamingInto: channel)
        }
    }

    /// Lazily initializes and owns one `BasaltEngineSession` per `BasaltLanguageModelExecutor`.
    @available(macOS 27.0, *)
    private actor SessionRuntime {
        let configuration: BasaltLanguageModel.Configuration
        let modelID: String
        private var loaded: BasaltEngineSession?

        init(configuration: BasaltLanguageModel.Configuration) {
            self.configuration = configuration
            self.modelID = configuration.modelURL.deletingPathExtension().lastPathComponent
        }

        func session() async throws -> BasaltEngineSession {
            if let loaded { return loaded }
            let created = try await BasaltEngineSession(
                modelURL: configuration.modelURL,
                modelName: modelID,
                contextCapacity: configuration.contextCapacity,
                cacheBudgetBytes: configuration.cacheBudgetBytes,
                slotCount: 2,
                acceleratorMode: configuration.preferMetal ? .metal : .cpu,
                precompilePrefill: configuration.preferMetal,
                lockWeights: configuration.lockWeights)
            loaded = created
            return created
        }

        func respond(
            to request: LanguageModelExecutorGenerationRequest,
            streamingInto channel: LanguageModelExecutorGenerationChannel
        ) async throws {
            let session = try await session()
            let schemaJSON = try validateSchema(request.schema)
            let turns = BasaltTranscriptCodec.turns(from: request.transcript)
            let tools = BasaltTranscriptCodec.tools(from: request.enabledToolDefinitions)
            let thinking: BasaltEngineSession.ThinkingMode =
                switch configuration.thinking {
                    case nil: .automatic
                    case true?: .enabled
                    case false?: .disabled
                }
            let sampled = BasaltTranscriptCodec.sampling(from: request.generationOptions)
            let probe = BasaltEngineSession.GenerationRequest(
                turns: turns, jsonSchema: schemaJSON, tools: tools,
                thinking: thinking, thinkingBudget: configuration.thinkingBudget)
            let promptCount = await session.promptTokens(for: probe).count
            let capacity = configuration.contextCapacity
            if promptCount >= capacity {
                throw LanguageModelError.contextSizeExceeded(
                    .init(
                        contextSize: capacity, tokenCount: promptCount,
                        debugDescription:
                            "Prompt requires \(promptCount) tokens, exceeding contextCapacity=\(capacity)."))
            }

            let available = Swift.max(1, capacity - promptCount)
            let fallbackBudget = session.defaultMaxTokens(thinking: thinking, fallback: 512)
            let maxTokens = Swift.min(sampled.maxTokens ?? fallbackBudget, available)
            let genReq = BasaltEngineSession.GenerationRequest(
                turns: turns, maxTokens: maxTokens, temperature: sampled.temperature ?? 0,
                topP: sampled.topP, topK: sampled.topK, seed: sampled.seed,
                jsonSchema: schemaJSON, tools: tools,
                thinking: thinking, thinkingBudget: configuration.thinkingBudget)

            try await stream(genReq, requestID: request.id, promptTokens: promptCount, via: session, into: channel)
        }

        private func stream(
            _ request: BasaltEngineSession.GenerationRequest,
            requestID: UUID,
            promptTokens: Int,
            via session: BasaltEngineSession,
            into channel: LanguageModelExecutorGenerationChannel
        ) async throws {
            let t0 = ContinuousClock.now
            let entryID = UUID().uuidString
            let reasoningEntryID = UUID().uuidString
            var opened = false
            var firstTokenLatency: Duration?
            var cachedTokens = 0
            var completionTokens = 0
            var reasoningTokens = 0

            for try await event in session.streamGenerate(request) {
                if !opened {
                    opened = true
                    cachedTokens = event.cachedPromptTokens
                    await emitOpeningMetadata(
                        entryID: entryID, requestID: requestID, promptTokens: event.promptTokens,
                        cachedTokens: cachedTokens, channel: channel)
                }
                if !event.reasoning.isEmpty {
                    if firstTokenLatency == nil { firstTokenLatency = ContinuousClock.now - t0 }
                    await channel.send(
                        .reasoning(entryID: reasoningEntryID, action: .appendText(event.reasoning, tokenCount: 1)))
                }
                if !event.piece.isEmpty {
                    if firstTokenLatency == nil { firstTokenLatency = ContinuousClock.now - t0 }
                    await channel.send(
                        .response(entryID: entryID, action: .appendText(event.piece, tokenCount: 1)))
                }
                if event.isDone {
                    completionTokens = event.completionTokens
                    reasoningTokens = event.reasoningTokens
                    if !event.toolCalls.isEmpty {
                        let toolEntryID = UUID().uuidString
                        for call in event.toolCalls {
                            await channel.send(
                                .toolCalls(
                                    entryID: toolEntryID,
                                    action: .toolCall(
                                        id: call.id.isEmpty ? UUID().uuidString : call.id,
                                        name: call.function.name,
                                        action: .appendArguments(call.function.arguments, tokenCount: 1))))
                        }
                    }
                }
            }
            if !opened {
                await emitOpeningMetadata(
                    entryID: entryID, requestID: requestID, promptTokens: promptTokens,
                    cachedTokens: 0, channel: channel)
            }
            await emitClosingMetrics(
                ClosingMetrics(
                    entryID: entryID, startedAt: t0, firstTokenLatency: firstTokenLatency,
                    promptTokens: promptTokens, cachedTokens: cachedTokens,
                    completionTokens: completionTokens, reasoningTokens: reasoningTokens),
                channel: channel)
        }

        private func validateSchema(_ schema: GenerationSchema?) throws -> String? {
            guard let schema else { return nil }
            guard let schemaJSON = BasaltTranscriptCodec.encodeSchemaJSON(schema) else {
                throw LanguageModelError.unsupportedGenerationGuide(
                    .init(
                        schemaName: schema.name,
                        debugDescription: "Could not encode GenerationSchema to JSON Schema."))
            }
            do {
                _ = try JSONGrammar(schema: schemaJSON)
            } catch {
                throw LanguageModelError.unsupportedGenerationGuide(
                    .init(
                        schemaName: schema.name,
                        debugDescription: "Basalt JSONGrammar could not compile GenerationSchema: \(error)"))
            }
            return schemaJSON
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

        private struct ClosingMetrics {
            let entryID: String
            let startedAt: ContinuousClock.Instant
            let firstTokenLatency: Duration?
            let promptTokens: Int
            let cachedTokens: Int
            let completionTokens: Int
            let reasoningTokens: Int
        }

        private func emitClosingMetrics(
            _ m: ClosingMetrics, channel: LanguageModelExecutorGenerationChannel
        ) async {
            let elapsed = ContinuousClock.now - m.startedAt
            let seconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18
            let tokPerSec = seconds > 0 ? Double(m.completionTokens) / seconds : 0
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
                        output: .init(totalTokenCount: m.completionTokens, reasoningTokenCount: m.reasoningTokens))))
        }
    }
#endif
