import AemiJSON
public import AemiMCP
import AemiMCPHTTP
import Foundation
import HTTPCore
public import HTTPServer

/// Composes Basalt's HTTP application exclusively out of `AemiHTTP` primitives:
/// - `MiddlewareChain` (`RequestIDMiddleware`, `SecurityHeadersMiddleware`, `CORSMiddleware`,
///   `BodyLimitMiddleware`) owns all HTTP plumbing, headers, CORS, and body-size enforcement.
/// - `Router` + `RouteGroup("/v1")` owns route matching, `HEAD`, `OPTIONS`, `405`, and `404`.
/// - `RequestBody.decode(using:for:)` + `ServerResponse.encoded(_:using:)` + `ServerResponse.problem(...)`
///   + `ServerResponse.serverSentEvents(...)` own all wire serialization and RFC 9457 error formatting.
/// - `MCPHTTPResponder` (`AemiMCPHTTP`) owns the Streamable HTTP `/mcp` endpoint (including Origin checks).
public enum BasaltHTTPRouter {
    /// Default request-body cap enforced by `AemiHTTP`'s `BodyLimitMiddleware` (2 MiB).
    public static let defaultMaxBodyBytes = 2 * 1024 * 1024

    /// Builds the full `AemiHTTP` responder stack (middleware chain wrapping the route table).
    public static func makeResponder(
        session: BasaltEngineSession,
        mcpServer: MCPServer,
        maxBodyBytes: Int = defaultMaxBodyBytes
    ) -> MiddlewareChain {
        let router = makeRouter(session: session, mcpServer: mcpServer)
        return MiddlewareChain(
            [
                RequestIDMiddleware(),
                SecurityHeadersMiddleware(),
                CORSMiddleware(),
                BodyLimitMiddleware(maxBytes: maxBodyBytes)
            ],
            terminatingAt: router)
    }

    /// Builds the bare `AemiHTTP` `Router` without outer middleware (for callers composing their own chain).
    public static func makeRouter(
        session: BasaltEngineSession,
        mcpServer: MCPServer
    ) -> Router {
        let mcpHTTP = MCPHTTPResponder(server: mcpServer, endpointPath: "/mcp", healthPath: nil)
        return Router {
            Route.get("/health") { _, _, _ in
                encodeJSON(
                    HealthResponse(
                        status: "ok", model: session.modelName, backend: session.backendSummary))
            }
            RouteGroup("/v1") {
                Route.get("/models") { _, _, _ in
                    encodeJSON(
                        ModelListResponse(
                            object: "list",
                            data: [
                                .init(id: session.modelName, object: "model", owned_by: "basalt")
                            ]))
                }
                Route.post("/chat/completions") { request, body, context in
                    await handleChatCompletions(
                        request: request, body: body, context: context, session: session)
                }
                Route.post("/embeddings") { request, body, _ in
                    await handleEmbeddings(request: request, body: body, session: session)
                }
            }
            Route.post("/mcp") { request, body, context in
                await mcpHTTP.respond(to: request, body: body, context: context)
            }
        }
    }

    private static func handleChatCompletions(
        request: HTTPRequest,
        body: RequestBody,
        context: RequestContext,
        session: BasaltEngineSession
    ) async -> ServerResponse {
        let decoded: ChatCompletionsRequest
        do {
            decoded = try await body.decode(
                using: AemiJSONDecoder(ChatCompletionsRequest.self), for: request)
        } catch {
            return .problem(status: .badRequest, detail: "Invalid chat completions payload.")
        }

        let req = BasaltEngineSession.GenerationRequest(
            messages: decoded.messages.map { ($0.role, $0.content) },
            maxTokens: decoded.max_tokens ?? 128,
            temperature: decoded.temperature ?? 0.0)
        let completionID = context.id.map { "chatcmpl-\($0)" } ?? "chatcmpl-basalt"

        if decoded.stream == true {
            let modelId = session.modelName
            let chunkEncoder = AemiJSONEncoder(ChatCompletionChunk.self)
            return .serverSentEvents { writer in
                let result = try await session.generate(req) { piece in
                    let chunk = ChatCompletionChunk(
                        id: completionID, object: "chat.completion.chunk", model: modelId,
                        choices: [.init(index: 0, delta: .init(content: piece), finish_reason: nil)])
                    if let payload = try? chunkEncoder.encode(chunk) {
                        try? await writer.write(sseFrame(payload))
                    }
                }
                let doneChunk = ChatCompletionChunk(
                    id: completionID, object: "chat.completion.chunk", model: modelId,
                    choices: [.init(index: 0, delta: .init(content: nil), finish_reason: result.finishReason)])
                if let payload = try? chunkEncoder.encode(doneChunk) {
                    try await writer.write(sseFrame(payload))
                }
                try await writer.write(Array("data: [DONE]\n\n".utf8))
            }
        }

        do {
            let result = try await session.generate(req)
            return encodeJSON(
                ChatCompletionResponse(
                    id: completionID,
                    object: "chat.completion",
                    model: session.modelName,
                    choices: [
                        .init(
                            index: 0,
                            message: .init(role: "assistant", content: result.text),
                            finish_reason: result.finishReason)
                    ],
                    usage: .init(
                        prompt_tokens: result.promptTokens,
                        completion_tokens: result.completionTokens,
                        total_tokens: result.promptTokens + result.completionTokens,
                        cached_prefix_tokens: result.cachedPrefixTokens)))
        } catch {
            return .problem(status: .internalServerError, detail: String(describing: error))
        }
    }

    private static func handleEmbeddings(
        request: HTTPRequest,
        body: RequestBody,
        session: BasaltEngineSession
    ) async -> ServerResponse {
        let decoded: EmbeddingsRequest
        do {
            decoded = try await body.decode(
                using: AemiJSONDecoder(EmbeddingsRequest.self), for: request)
        } catch {
            return .problem(status: .badRequest, detail: "Invalid embeddings payload.")
        }
        do {
            let (vec, promptTokens) = try await session.embed(decoded.input)
            return encodeJSON(
                EmbeddingsResponse(
                    object: "list",
                    data: [.init(object: "embedding", index: 0, embedding: vec)],
                    model: session.modelName,
                    usage: .init(prompt_tokens: promptTokens, total_tokens: promptTokens)))
        } catch {
            return .problem(status: .internalServerError, detail: String(describing: error))
        }
    }

    private static func encodeJSON<Value: Encodable & Sendable>(
        _ value: Value, status: HTTPStatus = .ok
    ) -> ServerResponse {
        do {
            return try .encoded(value, using: AemiJSONEncoder(Value.self), status: status)
        } catch {
            return .problem(status: .internalServerError, detail: "Response encoding failed.")
        }
    }

    private static func sseFrame(_ jsonBytes: [UInt8]) -> [UInt8] {
        var frame: [UInt8] = Array("data: ".utf8)
        frame.reserveCapacity(jsonBytes.count + 8)
        frame.append(contentsOf: jsonBytes)
        frame.append(contentsOf: "\n\n".utf8)
        return frame
    }
}
