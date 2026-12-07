import AemiJSON
public import AemiMCP
import AemiMCPHTTP
import BasaltCore
import BasaltEngine
import Foundation
import HTTPCore
public import HTTPServer

/// Composes Basalt's HTTP application exclusively out of `AemiHTTP` primitives:
/// - `MiddlewareChain` (`RequestIDMiddleware`, `SecurityHeadersMiddleware`, `CORSMiddleware`,
///   `BodyLimitMiddleware`) owns HTTP plumbing, headers, CORS, and body-size enforcement.
/// - `Router` + `RouteGroup("/v1")` owns route matching, `HEAD`, `OPTIONS`, `405`, and `404`.
/// - `RequestBody.decode(using:for:)` + `ServerResponse.encoded(_:using:)` + `ServerResponse.problem(...)`
///   + `ServerResponse.serverSentEvents(...)` own wire serialization and RFC 9457 error formatting.
/// - `MCPHTTPResponder` (`AemiMCPHTTP`) owns the Streamable HTTP `/mcp` endpoint (including Origin checks).
public enum BasaltHTTPRouter {
    /// Default request-body cap enforced by `AemiHTTP`'s `BodyLimitMiddleware` (4 MiB).
    public static let defaultMaxBodyBytes = 4 * 1024 * 1024

    /// Builds the full `AemiHTTP` responder stack (middleware chain wrapping the route table),
    /// supporting single-model or `--model-dir` multi-model registry serving.
    public static func makeResponder(
        session: BasaltEngineSession,
        mcpServer: MCPServer,
        registry: BasaltModelRegistry? = nil,
        maxBodyBytes: Int = defaultMaxBodyBytes
    ) -> MiddlewareChain {
        let effectiveRegistry = registry ?? BasaltModelRegistry(primarySession: session)
        let router = makeRouter(
            session: session, mcpServer: mcpServer, registry: effectiveRegistry)
        return MiddlewareChain(
            [
                RequestIDMiddleware(),
                SecurityHeadersMiddleware(),
                CORSMiddleware(),
                BodyLimitMiddleware(maxBytes: maxBodyBytes),
                LoadSheddingMiddleware(
                    maxInflight: Swift.max(8, session.slotCount * 4),
                    maxQueue: 64,
                    targetSojourn: .seconds(30),
                    interval: .seconds(60),
                    retryAfterSeconds: 2)
            ],
            terminatingAt: router)
    }

    /// Builds the bare `AemiHTTP` `Router` without outer middleware (for callers composing their own chain).
    public static func makeRouter(
        session: BasaltEngineSession,
        mcpServer: MCPServer,
        registry: BasaltModelRegistry? = nil
    ) -> Router {
        let effectiveRegistry = registry ?? BasaltModelRegistry(primarySession: session)
        let mcpHTTP = MCPHTTPResponder(server: mcpServer, endpointPath: "/mcp", healthPath: nil)
        return Router {
            Route.get("/health") { _, _, _ in
                encodeJSON(
                    HealthResponse(
                        status: "ok", model: session.modelName,
                        accelerator: session.effectiveAcceleratorMode,
                        backend: session.backendSummary))
            }
            Route.post("/tokenize") { request, body, _ in
                await handleTokenize(request: request, body: body, session: session)
            }
            Route.post("/detokenize") { request, body, _ in
                await handleDetokenize(request: request, body: body, session: session)
            }
            RouteGroup("/v1") {
                Route.get("/models") { _, _, _ in
                    await handleListModels(session: session, registry: effectiveRegistry)
                }
                Route.post("/chat/completions") { request, body, context in
                    await handleChatCompletions(
                        request: request, body: body, context: context,
                        registry: effectiveRegistry)
                }
                Route.post("/completions") { request, body, context in
                    await handleTextCompletions(
                        request: request, body: body, context: context,
                        registry: effectiveRegistry)
                }
                Route.post("/messages") { request, body, context in
                    await handleAnthropicMessages(
                        request: request, body: body, context: context,
                        registry: effectiveRegistry)
                }
                Route.post("/embeddings") { request, body, _ in
                    await handleEmbeddings(
                        request: request, body: body, registry: effectiveRegistry)
                }
            }
            RouteGroup("/api") {
                Route.get("/tags") { _, _, _ in await handleOllamaTags(registry: effectiveRegistry) }
                Route.post("/show") { request, body, _ in
                    await handleOllamaShow(request: request, body: body, registry: effectiveRegistry)
                }
                Route.post("/generate") { request, body, _ in
                    await handleOllamaGenerate(request: request, body: body, registry: effectiveRegistry)
                }
                Route.post("/chat") { request, body, _ in
                    await handleOllamaChat(request: request, body: body, registry: effectiveRegistry)
                }
                Route.post("/embed") { request, body, _ in
                    await handleOllamaEmbed(request: request, body: body, registry: effectiveRegistry)
                }
            }
            Route.post("/mcp") { request, body, context in
                await mcpHTTP.respond(to: request, body: body, context: context)
            }
        }
    }
}

extension BasaltHTTPRouter {
    private static func handleListModels(
        session: BasaltEngineSession, registry: BasaltModelRegistry
    ) async -> ServerResponse {
        let arch = session.architecture
        let entries = await registry.listModels()
        let cards: [ModelCard] =
            entries.isEmpty
            ? [
                ModelCard(
                    id: session.modelName, object: "model", owned_by: "basalt",
                    architecture: arch.architecture, layers: arch.layerCount,
                    embedding_dimension: arch.embeddingDimension,
                    vocabulary_size: arch.vocabularySize,
                    accelerator: session.effectiveAcceleratorMode,
                    backends: session.backendSummary)
            ]
            : entries.map { entry in
                let isPrimary = entry.id == session.modelName
                return ModelCard(
                    id: entry.id, object: "model", owned_by: "basalt",
                    architecture: isPrimary ? arch.architecture : "gguf",
                    layers: isPrimary ? arch.layerCount : 0,
                    embedding_dimension: isPrimary ? arch.embeddingDimension : 0,
                    vocabulary_size: isPrimary ? arch.vocabularySize : 0,
                    accelerator: isPrimary ? session.effectiveAcceleratorMode : "unloaded",
                    backends: session.backendSummary)
            }
        return encodeJSON(ModelListResponse(object: "list", data: cards))
    }

    // MARK: - /tokenize & /detokenize

    private static func handleTokenize(
        request: HTTPRequest, body: RequestBody, session: BasaltEngineSession
    ) async -> ServerResponse {
        let decoded: TokenizeRequest
        do {
            decoded = try await body.decode(
                using: AemiJSONBodyDecoder<TokenizeRequest>(), for: request)
        } catch {
            return .problem(status: .badRequest, detail: "Invalid /tokenize payload.")
        }
        return encodeJSON(TokenizeResponse(tokens: await session.tokenize(decoded.content)))
    }

    private static func handleDetokenize(
        request: HTTPRequest, body: RequestBody, session: BasaltEngineSession
    ) async -> ServerResponse {
        let decoded: DetokenizeRequest
        do {
            decoded = try await body.decode(
                using: AemiJSONBodyDecoder<DetokenizeRequest>(), for: request)
        } catch {
            return .problem(status: .badRequest, detail: "Invalid /detokenize payload.")
        }
        return encodeJSON(DetokenizeResponse(content: await session.detokenize(decoded.tokens)))
    }

    // MARK: - OpenAI /v1/chat/completions

    private static func handleChatCompletions(
        request: HTTPRequest,
        body: RequestBody,
        context: RequestContext,
        registry: BasaltModelRegistry
    ) async -> ServerResponse {
        let decoded: ChatCompletionRequest
        do {
            decoded = try await body.decode(
                using: AemiJSONBodyDecoder<ChatCompletionRequest>(), for: request)
        } catch {
            return .problem(status: .badRequest, detail: "Invalid chat completions payload.")
        }

        let resolved: (session: BasaltEngineSession, profile: BasaltModelRegistry.Profile?)
        do {
            resolved = try await registry.session(for: decoded.model)
        } catch {
            return modelNotFoundProblem(for: decoded.model)
        }
        let session = resolved.session
        let genReq = buildChatRequest(decoded, session: session, profile: resolved.profile)
        let completionID = context.id.map { "chatcmpl-\($0)" } ?? "chatcmpl-basalt"
        let created = Int(Date().timeIntervalSince1970)
        let modelID = decoded.model ?? session.modelName
        let fingerprint = "basalt-seed-\(genReq.seed)"

        if decoded.stream == true {
            return stampingSeed(
                genReq.seed,
                on: makeChatSSE(
                    session: session, request: genReq, completionID: completionID,
                    created: created, modelID: modelID,
                    includeUsage: decoded.stream_options?.include_usage ?? false))
        }

        do {
            let result = try await session.generate(genReq)
            let message = ChatMessage(
                role: "assistant",
                content: result.text.isEmpty && !result.toolCalls.isEmpty ? nil : result.text,
                tool_calls: result.toolCalls.isEmpty ? nil : result.toolCalls,
                reasoning_content: result.reasoning.isEmpty ? nil : result.reasoning)
            let resp = encodeJSON(
                ChatCompletionResponse(
                    id: completionID, object: "chat.completion", created: created, model: modelID,
                    system_fingerprint: fingerprint,
                    choices: [
                        ChatCompletionChoice(
                            index: 0, message: message, finish_reason: result.finishReason)
                    ],
                    usage: UsageStats(
                        prompt_tokens: result.promptTokens,
                        completion_tokens: result.completionTokens,
                        total_tokens: result.promptTokens + result.completionTokens,
                        cached_prefix_tokens: result.cachedPromptTokens,
                        reasoning_tokens: result.reasoningTokens)))
            return stampingSeed(result.seed, on: resp)
        } catch {
            return inferenceProblem(for: error)
        }
    }

    private static func buildChatRequest(
        _ decoded: ChatCompletionRequest,
        session: BasaltEngineSession,
        profile: BasaltModelRegistry.Profile? = nil
    ) -> BasaltEngineSession.GenerationRequest {
        let thinking = resolve(thinking(of: decoded), profile: profile)
        var messages: [(String, String)] = decoded.messages.map { msg in
            var content = msg.content ?? ""
            if msg.role == "assistant" {
                content = Self.content(content, reasoning: msg.reasoning_content, in: session)
            }
            if let calls = msg.tool_calls, !calls.isEmpty {
                let rendered =
                    calls.map { call in
                        "<tool_call>{\"name\":\"\(call.function.name)\",\"arguments\":\(call.function.arguments)}</tool_call>"
                    }
                    .joined(separator: "\n")
                content = content.isEmpty ? rendered : "\(content)\n\(rendered)"
            }
            if msg.role == "tool", let name = msg.name ?? msg.tool_call_id {
                return ("user", "<tool_response name=\"\(name)\">\(content)</tool_response>")
            }
            return (msg.role, content)
        }
        if let prefix = profile?.systemPrefix {
            messages.insert(("system", prefix), at: 0)
        }
        let imageSources = decoded.messages.flatMap(\.allImageSources)
        return BasaltEngineSession.GenerationRequest(
            messages: messages,
            maxTokens: decoded.max_completion_tokens ?? decoded.max_tokens
                ?? profile?.defaultMaxTokens ?? session.defaultMaxTokens(thinking: thinking.mode, fallback: 128),
            temperature: decoded.temperature ?? profile?.defaultTemperature
                ?? session.defaultTemperature(thinking: thinking.mode, fallback: 0.0),
            topP: decoded.top_p,
            topK: decoded.top_k,
            minP: decoded.min_p,
            typicalP: decoded.typical_p,
            topNSigma: decoded.top_n_sigma,
            presencePenalty: decoded.presence_penalty ?? 0,
            frequencyPenalty: decoded.frequency_penalty ?? 0,
            repetitionPenalty: decoded.repetition_penalty ?? 1,
            dryMultiplier: decoded.dry_multiplier ?? 0,
            dryBase: decoded.dry_base ?? 1.75,
            dryAllowedLength: decoded.dry_allowed_length ?? 2,
            seed: resolveRequestSeed(decoded.seed),
            stopStrings: decoded.stop?.strings ?? [],
            logitBias: parseLogitBias(decoded.logit_bias),
            jsonSchema: resolveJSONSchema(from: decoded.response_format),
            tools: decoded.tools ?? [],
            imageSources: imageSources,
            continueFinalMessage:
                decoded.continue_final_message == true
                || decoded.add_generation_prompt == false,
            thinking: thinking.mode,
            thinkingBudget: thinking.budget)
    }

    private static func makeChatSSE(
        session: BasaltEngineSession,
        request: BasaltEngineSession.GenerationRequest,
        completionID: String,
        created: Int,
        modelID: String,
        includeUsage: Bool
    ) -> ServerResponse {
        let fingerprint = "basalt-seed-\(request.seed)"
        let chunkEncoder = AemiJSONBodyEncoder<ChatStreamChunk>()
        return .serverSentEvents { writer in
            let keepAlive = startSSEKeepAlive(writer: writer)
            defer { keepAlive.cancel() }
            let openChunk = ChatStreamChunk(
                id: completionID, object: "chat.completion.chunk", created: created, model: modelID,
                system_fingerprint: fingerprint,
                choices: [
                    ChatStreamChoice(
                        index: 0,
                        delta: ChatDelta(role: "assistant", content: nil, tool_calls: nil),
                        finish_reason: nil)
                ],
                usage: nil)
            if let payload = try? chunkEncoder.encode(openChunk) {
                try? await writer.write(sseFrame(payload))
            }
            for try await event in session.streamGenerate(request) {
                keepAlive.cancel()
                // Reasoning first: one step can close the block and begin the answer.
                let deltas = [
                    event.reasoning.isEmpty
                        ? nil : ChatDelta(role: nil, content: nil, tool_calls: nil, reasoning_content: event.reasoning),
                    event.piece.isEmpty ? nil : ChatDelta(role: nil, content: event.piece, tool_calls: nil)
                ]
                for delta in deltas.compactMap(\.self) {
                    let chunk = ChatStreamChunk(
                        id: completionID, object: "chat.completion.chunk", created: created,
                        model: modelID, system_fingerprint: fingerprint,
                        choices: [ChatStreamChoice(index: 0, delta: delta, finish_reason: nil)],
                        usage: nil)
                    if let payload = try? chunkEncoder.encode(chunk) {
                        try? await writer.write(sseFrame(payload))
                    }
                }
                if event.isDone {
                    let usage =
                        includeUsage
                        ? UsageStats(
                            prompt_tokens: event.promptTokens,
                            completion_tokens: event.completionTokens,
                            total_tokens: event.promptTokens + event.completionTokens,
                            cached_prefix_tokens: event.cachedPromptTokens,
                            reasoning_tokens: event.reasoningTokens)
                        : nil
                    let doneChunk = ChatStreamChunk(
                        id: completionID, object: "chat.completion.chunk", created: created,
                        model: modelID, system_fingerprint: fingerprint,
                        choices: [
                            ChatStreamChoice(
                                index: 0,
                                delta: ChatDelta(
                                    role: nil, content: nil,
                                    tool_calls: event.toolCalls.isEmpty ? nil : event.toolCalls),
                                finish_reason: event.finishReason ?? "stop")
                        ],
                        usage: usage)
                    if let payload = try? chunkEncoder.encode(doneChunk) {
                        try? await writer.write(sseFrame(payload))
                    }
                }
            }
            try? await writer.write(SSEEvent(data: "[DONE]").serialized())
        }
    }

    // MARK: - Embeddings

    private static func handleEmbeddings(
        request: HTTPRequest,
        body: RequestBody,
        registry: BasaltModelRegistry
    ) async -> ServerResponse {
        let decoded: EmbeddingRequest
        do {
            decoded = try await body.decode(
                using: AemiJSONBodyDecoder<EmbeddingRequest>(), for: request)
        } catch {
            return .problem(status: .badRequest, detail: "Invalid embeddings payload.")
        }
        let resolved: (session: BasaltEngineSession, profile: BasaltModelRegistry.Profile?)
        do {
            resolved = try await registry.session(for: decoded.model)
        } catch {
            return modelNotFoundProblem(for: decoded.model)
        }
        let session = resolved.session
        do {
            let (vec, promptTokens) = try await session.embed(decoded.input)
            return encodeJSON(
                EmbeddingResponse(
                    object: "list",
                    data: [.init(object: "embedding", index: 0, embedding: vec)],
                    model: decoded.model ?? session.modelName,
                    usage: UsageStats(
                        prompt_tokens: promptTokens, completion_tokens: 0,
                        total_tokens: promptTokens)))
        } catch {
            return inferenceProblem(for: error)
        }
    }
}

extension BasaltHTTPRouter {
    // MARK: - Shared Utilities

    static func resolveJSONSchema(from format: ResponseFormatWire?) -> String? {
        guard let format else { return nil }
        switch format.type {
            case "json_schema":
                return format.json_schema?.schema?.jsonString()
            case "json_object":
                return #"{"type":"object","additionalProperties":true}"#
            default:
                return nil
        }
    }

    static func parseLogitBias(_ wire: [String: Float]?) -> [Int: Float] {
        guard let wire else { return [:] }
        var result: [Int: Float] = [:]
        result.reserveCapacity(wire.count)
        for (key, value) in wire {
            if let id = Int(key) { result[id] = value }
        }
        return result
    }

    static func resolveRequestSeed(_ requested: UInt64?) -> UInt64 {
        requested ?? UInt64.random(in: 1 ... UInt64.max)
    }

    static func stampingSeed(_ seed: UInt64, on response: ServerResponse) -> ServerResponse {
        var updated = response
        if let field = HTTPFieldName("x-basalt-seed") {
            _ = updated.head.headerFields.setValue(String(seed), for: field)
        }
        return updated
    }

    static func modelNotFoundProblem(for model: String?) -> ServerResponse {
        let label = model ?? "default"
        return .problem(
            status: .notFound,
            detail: "Requested model '\(label)' could not be loaded.",
            title: "Model Not Found")
    }

    static func inferenceProblem(for error: any Error) -> ServerResponse {
        if let engineError = error as? EngineError {
            switch engineError {
                case .cacheCapacityExceeded(let requested, let capacity):
                    return .problem(
                        status: .badRequest,
                        detail:
                            "Prompt length (\(requested) tokens) exceeds the server's context capacity (\(capacity) tokens).",
                        title: "Context Length Exceeded")
                case .noTokenAllowed:
                    return .problem(
                        status: .unprocessableContent,
                        detail: "Decoding constraints or logit bias left no valid token to sample.",
                        title: "Unsatisfiable Constraint")
                case .unsupportedOperation(_, let op):
                    return .problem(
                        status: .badRequest,
                        detail: op,
                        title: "Unsupported Operation")
                default:
                    FileHandle.standardError.write(
                        Data("[basalt-server] inference error: \(engineError)\n".utf8))
                    return .problem(
                        status: .internalServerError,
                        detail: "Inference failed due to an internal engine error.",
                        title: "Inference Error")
            }
        }
        if error is CancellationError {
            return .problem(
                status: .serviceUnavailable,
                detail: "Request was cancelled before completion.",
                title: "Request Cancelled")
        }
        FileHandle.standardError.write(
            Data("[basalt-server] internal error: \(error)\n".utf8))
        return .problem(
            status: .internalServerError,
            detail: "Inference failed due to an internal server error.",
            title: "Internal Server Error")
    }

    static func encodeJSON<Value: Encodable & Sendable>(
        _ value: Value, status: HTTPStatus = .ok
    ) -> ServerResponse {
        do {
            return try .encoded(value, using: AemiJSONBodyEncoder<Value>(), status: status)
        } catch {
            return .problem(status: .internalServerError, detail: "Response encoding failed.")
        }
    }

    static func sseFrame(_ jsonBytes: [UInt8], event: String? = nil) -> [UInt8] {
        SSEEvent(data: String(decoding: jsonBytes, as: UTF8.self), event: event).serialized()
    }
}
