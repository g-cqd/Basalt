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
    ///
    /// When `allowedOrigins` is empty, cross-origin access is restricted to loopback origins (or explicit
    /// `allowedOrigins`) rather than wildcard `*`, preventing malicious web pages from calling a local
    /// inference server cross-origin (CWE-942).
    public static func makeResponder(
        session: BasaltEngineSession,
        mcpServer: MCPServer,
        registry: BasaltModelRegistry? = nil,
        maxBodyBytes: Int = defaultMaxBodyBytes,
        apiKey: String? = nil,
        allowedOrigins: [String] = []
    ) -> MiddlewareChain {
        let effectiveRegistry = registry ?? BasaltModelRegistry(primarySession: session)
        let allowedOriginSet = Set(allowedOrigins)
        let router = makeRouter(
            session: session,
            mcpServer: mcpServer,
            registry: effectiveRegistry,
            allowedOrigins: allowedOriginSet)
        let corsOrigin: CORSMiddleware.AllowedOrigin =
            allowedOrigins.isEmpty
            ? .predicate { origin in MCPHTTPResponder.isAllowedOrigin(origin, allowlist: []) }
            : .allowList(allowedOrigins)
        let cors = CORSMiddleware(
            allowedOrigin: corsOrigin,
            allowedHeaders: [
                "content-type", "authorization", "x-api-key", "anthropic-version",
                "mcp-session-id", "mcp-protocol-version", "last-event-id"
            ],
            exposedHeaders: ["X-Basalt-Seed", "X-Request-ID", "mcp-session-id"])
        var middlewares: [any HTTPMiddleware] = [
            RequestIDMiddleware(),
            SecurityHeadersMiddleware(),
            cors
        ]
        if let apiKey, !apiKey.isEmpty {
            middlewares.append(APIKeyAuthMiddleware(apiKey: apiKey))
        }
        middlewares.append(BodyLimitMiddleware(maxBytes: maxBodyBytes))
        middlewares.append(
            LoadSheddingMiddleware(
                maxInflight: Swift.max(8, session.slotCount * 4),
                maxQueue: 64,
                targetSojourn: .seconds(30),
                interval: .seconds(60),
                retryAfterSeconds: 2))
        return MiddlewareChain(middlewares, terminatingAt: router)
    }

    /// Builds the bare `AemiHTTP` `Router` without outer middleware (for callers composing their own chain).
    public static func makeRouter(
        session: BasaltEngineSession,
        mcpServer: MCPServer,
        registry: BasaltModelRegistry? = nil,
        allowedOrigins: Set<String> = []
    ) -> Router {
        let effectiveRegistry = registry ?? BasaltModelRegistry(primarySession: session)
        let responsesStore = ResponsesStore()
        let mcpHTTP = MCPHTTPResponder(
            server: mcpServer,
            endpointPath: "/mcp",
            healthPath: nil,
            allowedOrigins: allowedOrigins)
        return Router {
            Route.get("/health") { _, _, _ in
                encodeJSON(
                    HealthResponse(
                        status: "ok", model: session.modelName,
                        accelerator: session.effectiveAcceleratorMode,
                        backend: session.backendSummary))
            }
            Route.get("/metrics") { _, _, _ in await handleMetrics(session: session) }
            Route.get("/slots") { _, _, _ in await handleSlots(session: session) }
            Route.get("/lora-adapters") { _, _, _ in await handleListLoRAAdapters(session: session) }
            Route.post("/lora-adapters") { request, body, _ in
                await handleSetLoRAAdapters(request: request, body: body, session: session)
            }
            Route.post("/tokenize") { request, body, _ in
                await handleTokenize(request: request, body: body, session: session)
            }
            Route.post("/detokenize") { request, body, _ in
                await handleDetokenize(request: request, body: body, session: session)
            }
            Route.post("/infill") { request, body, _ in
                await handleInfill(request: request, body: body, registry: effectiveRegistry)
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
                Route.post("/responses") { request, body, context in
                    await handleResponses(
                        request: request, body: body, context: context,
                        registry: effectiveRegistry, store: responsesStore)
                }
                Route.get("/responses/:id") { _, _, context in
                    handleGetResponse(id: context.parameters["id"] ?? "", store: responsesStore)
                }
                Route.delete("/responses/:id") { _, _, context in
                    handleDeleteResponse(id: context.parameters["id"] ?? "", store: responsesStore)
                }
                Route.post("/messages") { request, body, context in
                    await handleAnthropicMessages(
                        request: request, body: body, context: context,
                        registry: effectiveRegistry)
                }
                Route.post("/messages/count_tokens") { request, body, _ in
                    await handleAnthropicCountTokens(
                        request: request, body: body, registry: effectiveRegistry)
                }
                Route.post("/embeddings") { request, body, _ in
                    await handleEmbeddings(
                        request: request, body: body, registry: effectiveRegistry)
                }
                Route.post("/score") { request, body, _ in
                    await handleScore(request: request, body: body, registry: effectiveRegistry)
                }
            }
            ollamaRoutes(session: session, registry: effectiveRegistry)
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
        if let problem = GenerationControls(decoded).validateToolChoice() {
            return .problem(status: .badRequest, detail: problem)
        }
        let session = resolved.session
        let genReq = buildChatRequest(decoded, session: session, profile: resolved.profile)
        let count = choiceCount(for: decoded.n)
        let completionID = context.id.map { "chatcmpl-\($0)" } ?? "chatcmpl-basalt"
        let created = Int(Date().timeIntervalSince1970)
        let modelID = decoded.model ?? session.modelName
        let fingerprint = "basalt-seed-\(genReq.seed)"

        if decoded.stream == true {
            return stampingSeed(
                genReq.seed,
                on: makeChatSSE(
                    session: session, request: genReq,
                    sse: OpenAISSEContext(
                        id: completionID, created: created, modelID: modelID, count: count,
                        includeUsage: decoded.stream_options?.include_usage ?? false)))
        }

        do {
            let (choices, usage) = try await generateChatChoices(session: session, request: genReq, count: count)
            let resp = encodeJSON(
                ChatCompletionResponse(
                    id: completionID, object: "chat.completion", created: created, model: modelID,
                    system_fingerprint: fingerprint, choices: choices, usage: usage))
            return stampingSeed(genReq.seed, on: resp)
        } catch {
            return inferenceProblem(for: error)
        }
    }

    private static func buildChatRequest(
        _ decoded: ChatCompletionRequest,
        session: BasaltEngineSession,
        profile: BasaltModelRegistry.Profile? = nil
    ) -> BasaltEngineSession.GenerationRequest {
        // Structured, for the model's own template to render tool calls, responses and past reasoning in the
        // syntax it was trained on; the engine flattens them itself where it frames the prompt by hand.
        let turns = decoded.messages.map { msg in
            BasaltEngineSession.Turn(
                role: msg.role, content: msg.content ?? "", reasoning: msg.reasoning_content,
                toolCalls: msg.tool_calls ?? [], toolCallID: msg.tool_call_id, name: msg.name)
        }
        return makeGenerationRequest(
            .turns(turns), images: decoded.messages.flatMap(\.allImageSources), controls: GenerationControls(decoded),
            thinking: thinking(of: decoded),
            continueFinalMessage: decoded.continue_final_message == true || decoded.add_generation_prompt == false,
            session: session, profile: profile)
    }

    private static func makeChatSSE(
        session: BasaltEngineSession, request: BasaltEngineSession.GenerationRequest, sse: OpenAISSEContext
    ) -> ServerResponse {
        let fingerprint = "basalt-seed-\(request.seed)"
        let chunkEncoder = AemiJSONBodyEncoder<ChatStreamChunk>()
        return .serverSentEvents { writer in
            let keepAlive = startSSEKeepAlive(writer: writer)
            defer { keepAlive.cancel() }
            var totals = (prompt: 0, cached: 0, completion: 0, reasoning: 0)
            for index in 0 ..< sse.count {
                let open = ChatStreamChunk(
                    id: sse.id, object: "chat.completion.chunk", created: sse.created, model: sse.modelID,
                    system_fingerprint: fingerprint,
                    choices: [
                        ChatStreamChoice(
                            index: index, delta: ChatDelta(role: "assistant", content: nil, tool_calls: nil),
                            finish_reason: nil)
                    ], usage: nil)
                if let payload = try? chunkEncoder.encode(open) { try? await writer.write(sseFrame(payload)) }
            }
            var finishedChoices = 0
            for try await (index, event) in streamChoices(session: session, request: request, count: sse.count) {
                keepAlive.cancel()
                if !event.logprobs.isEmpty {
                    let chunk = ChatStreamChunk(
                        id: sse.id, object: "chat.completion.chunk", created: sse.created, model: sse.modelID,
                        system_fingerprint: fingerprint,
                        choices: [
                            ChatStreamChoice(
                                index: index, delta: ChatDelta(role: nil, content: "", tool_calls: nil),
                                finish_reason: nil, logprobs: ChatLogprobs(event.logprobs))
                        ], usage: nil)
                    if let payload = try? chunkEncoder.encode(chunk) { try? await writer.write(sseFrame(payload)) }
                }
                let deltas = [
                    event.reasoning.isEmpty
                        ? nil
                        : ChatDelta(role: nil, content: nil, tool_calls: nil, reasoning_content: event.reasoning),
                    event.piece.isEmpty ? nil : ChatDelta(role: nil, content: event.piece, tool_calls: nil)
                ]
                for delta in deltas.compactMap(\.self) {
                    let chunk = ChatStreamChunk(
                        id: sse.id, object: "chat.completion.chunk", created: sse.created, model: sse.modelID,
                        system_fingerprint: fingerprint,
                        choices: [ChatStreamChoice(index: index, delta: delta, finish_reason: nil)], usage: nil)
                    if let payload = try? chunkEncoder.encode(chunk) { try? await writer.write(sseFrame(payload)) }
                }
                if event.isDone {
                    finishedChoices += 1
                    if index == 0 {
                        (totals.prompt, totals.cached) = (event.promptTokens, event.cachedPromptTokens)
                    }
                    totals.completion += event.completionTokens
                    totals.reasoning += event.reasoningTokens
                    let usage: UsageStats? =
                        sse.includeUsage && finishedChoices == sse.count
                        ? UsageStats(
                            prompt_tokens: totals.prompt, completion_tokens: totals.completion,
                            total_tokens: totals.prompt + totals.completion,
                            cached_prefix_tokens: totals.cached, reasoning_tokens: totals.reasoning)
                        : nil
                    let done = ChatStreamChunk(
                        id: sse.id, object: "chat.completion.chunk", created: sse.created, model: sse.modelID,
                        system_fingerprint: fingerprint,
                        choices: [
                            ChatStreamChoice(
                                index: index,
                                delta: ChatDelta(
                                    role: nil, content: nil,
                                    tool_calls: event.toolCalls.isEmpty ? nil : event.toolCalls),
                                finish_reason: event.finishReason ?? "stop")
                        ], usage: usage)
                    if let payload = try? chunkEncoder.encode(done) { try? await writer.write(sseFrame(payload)) }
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
