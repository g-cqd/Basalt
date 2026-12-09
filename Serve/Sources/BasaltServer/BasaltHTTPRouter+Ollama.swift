import AemiJSON
import BasaltCore
import BasaltEngine
import Foundation
import HTTPCore
import HTTPServer

// MARK: - Ollama Wire Models

public struct OllamaTagsResponse: Encodable, Sendable {
    public let models: [OllamaModelSummary]
}

public struct OllamaModelSummary: Encodable, Sendable {
    public let name: String
    public let model: String
    public let size: Int64
    public let details: OllamaModelDetails
}

public struct OllamaModelDetails: Encodable, Sendable {
    public let format: String
    public let family: String
    public let parameter_size: String
}

public struct OllamaShowRequest: Decodable, Sendable {
    public let name: String?
    public let model: String?
}

public struct OllamaShowResponse: Encodable, Sendable {
    public let modelfile: String
    public let details: OllamaModelDetails
    public let model_info: [String: RawJSONValue]
}

public struct OllamaGenerateRequest: Decodable, Sendable {
    public let model: String?
    public let prompt: String
    /// Optional fill-in-the-middle suffix (forces raw FIM encoding; requires a model with FIM tokens).
    public let suffix: String?
    public let system: String?
    public let images: [String]?
    public let stream: Bool?
    public let options: OllamaOptions?
    /// Whether a thinking model thinks (Ollama 0.9+).
    public let think: Bool?
    /// Ollama's `raw`: the prompt is sent as written, with no template — and so no thinking control.
    public let raw: Bool?
    /// `"json"`, or a JSON Schema object the answer must match.
    public let format: RawJSONValue?
    /// Per-token log-probabilities (Ollama 0.12+).
    public let logprobs: Bool?
    public let top_logprobs: Int?
}

public struct OllamaChatRequest: Decodable, Sendable {
    public let model: String?
    public let messages: [ChatMessage]
    public let stream: Bool?
    public let options: OllamaOptions?
    /// Whether a thinking model thinks (Ollama 0.9+).
    public let think: Bool?
    /// `"json"`, or a JSON Schema object the answer must match.
    public let format: RawJSONValue?
    public let tools: [ToolDefinitionWire]?
    /// Per-token log-probabilities (Ollama 0.12+).
    public let logprobs: Bool?
    public let top_logprobs: Int?
}

public struct OllamaOptions: Decodable, Sendable {
    public let num_predict: Int?
    public let temperature: Float?
    public let top_p: Float?
    public let top_k: Int?
    public let min_p: Float?
    public let typical_p: Float?
    public let repeat_penalty: Float?
    public let presence_penalty: Float?
    public let frequency_penalty: Float?
    public let seed: UInt64?
    public let stop: [String]?
}

public struct OllamaGenerateResponse: Encodable, Sendable {
    public let model: String
    public let response: String
    /// The reasoning a thinking model wrote, as Ollama reports it.
    public let thinking: String?
    public let done: Bool
    public let done_reason: String?
    public let prompt_eval_count: Int?
    public let eval_count: Int?
    public let logprobs: [ChatLogprobs.Token]?

    public init(
        model: String, response: String, thinking: String? = nil, done: Bool, done_reason: String?,
        prompt_eval_count: Int?, eval_count: Int?, logprobs: [ChatLogprobs.Token]? = nil
    ) {
        (self.model, self.response, self.thinking, self.done) = (model, response, thinking, done)
        (self.done_reason, self.prompt_eval_count, self.eval_count) = (done_reason, prompt_eval_count, eval_count)
        self.logprobs = logprobs
    }
}

/// An Ollama chat reply's message: the answer, and the reasoning under Ollama's `thinking` key.
public struct OllamaMessage: Encodable, Sendable {
    public let role: String
    public let content: String
    public let thinking: String?
    /// The calls the model made, Ollama's way: `arguments` an object, not a string.
    public let tool_calls: [OllamaToolCall]?

    public init(
        role: String = "assistant", content: String, thinking: String? = nil, toolCalls: [ToolCallWire] = []
    ) {
        (self.role, self.content, self.thinking) = (role, content, thinking)
        self.tool_calls = toolCalls.isEmpty ? nil : toolCalls.map(OllamaToolCall.init)
    }
}

public struct OllamaToolCall: Encodable, Sendable {
    public struct Function: Encodable, Sendable {
        public let name: String
        public let arguments: RawJSONValue
    }

    public let function: Function

    init(_ call: ToolCallWire) {
        let arguments =
            (try? Foundation.JSONDecoder().decode(RawJSONValue.self, from: Data(call.function.arguments.utf8)))
            ?? .object([:])
        function = Function(name: call.function.name, arguments: arguments)
    }
}

public struct OllamaChatResponse: Encodable, Sendable {
    public let model: String
    public let message: OllamaMessage
    public let done: Bool
    public let done_reason: String?
    public let prompt_eval_count: Int?
    public let eval_count: Int?
    public var logprobs: [ChatLogprobs.Token]?
}

public struct OllamaEmbedRequest: Decodable, Sendable {
    public let model: String?
    public let input: OllamaEmbedInput
}

public enum OllamaEmbedInput: Decodable, Sendable {
    case single(String)
    case list([String])

    public var strings: [String] {
        switch self {
            case .single(let s): [s]
            case .list(let arr): arr
        }
    }

    public init(from decoder: any Decoder) throws {
        let single = try decoder.singleValueContainer()
        if let s = try? single.decode(String.self) {
            self = .single(s)
        } else if let arr = try? single.decode([String].self) {
            self = .list(arr)
        } else {
            throw DecodingError.typeMismatch(
                OllamaEmbedInput.self,
                .init(codingPath: decoder.codingPath, debugDescription: "Expected String or [String]"))
        }
    }
}

public struct OllamaEmbedResponse: Encodable, Sendable {
    public let model: String
    public let embeddings: [[Float]]
}

// MARK: - Ollama Route Handlers + SSE Keep-Alive Helper

extension BasaltHTTPRouter {
    /// Emits SSE `: ping\n\n` keep-alive comments every `intervalSeconds` while waiting for the first
    /// token during long prompt prefills (prevents Claude Code / OpenCode / curl clients from timing out).
    static func startSSEKeepAlive(
        intervalSeconds: Double = 10.0,
        writer: any ResponseBodyWriter
    ) -> Task<Void, Never> {
        Task {
            let ns = UInt64(Swift.max(intervalSeconds, 0.5) * 1_000_000_000)
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: ns)
                guard !Task.isCancelled else { break }
                try? await writer.write(Array(": ping\n\n".utf8))
            }
        }
    }

    static func handleOllamaTags(registry: BasaltModelRegistry) async -> ServerResponse {
        let entries = await registry.listModels()
        let models = entries.map { e in
            OllamaModelSummary(
                name: e.id, model: e.id, size: e.byteSize,
                details: OllamaModelDetails(format: "gguf", family: "basalt", parameter_size: "local"))
        }
        return encodeJSON(OllamaTagsResponse(models: models))
    }

    static func handleOllamaShow(
        request: HTTPRequest, body: RequestBody, registry: BasaltModelRegistry
    ) async -> ServerResponse {
        let decoded = try? await body.decode(
            using: AemiJSONBodyDecoder<OllamaShowRequest>(), for: request)
        do {
            let (session, _) = try await registry.session(for: decoded?.model ?? decoded?.name)
            let arch = session.architecture
            return encodeJSON(
                OllamaShowResponse(
                    modelfile: "FROM \(session.modelURL.path)",
                    details: OllamaModelDetails(
                        format: "gguf", family: arch.architecture,
                        parameter_size: "\(arch.layerCount)L"),
                    model_info: [
                        "general.architecture": .string(arch.architecture),
                        "basalt.layers": .integer(Int64(arch.layerCount)),
                        "basalt.embedding_dimension": .integer(Int64(arch.embeddingDimension)),
                        "basalt.vocabulary_size": .integer(Int64(arch.vocabularySize)),
                        "basalt.backends": .string(session.backendSummary)
                    ]))
        } catch {
            return modelNotFoundProblem(for: decoded?.model)
        }
    }

    static func handleOllamaGenerate(
        request: HTTPRequest, body: RequestBody, registry: BasaltModelRegistry
    ) async -> ServerResponse {
        let decoded: OllamaGenerateRequest
        do {
            decoded = try await body.decode(
                using: AemiJSONBodyDecoder<OllamaGenerateRequest>(), for: request)
        } catch {
            return .problem(status: .badRequest, detail: "Invalid /api/generate payload.")
        }
        do {
            let (session, profile) = try await registry.session(for: decoded.model)
            if decoded.suffix != nil, !session.supportsFIM {
                return .problem(
                    status: .badRequest,
                    detail: "Model '\(session.modelName)' does not advertise fill-in-the-middle (FIM) tokens.")
            }
            // Templated, as Ollama renders `/api/generate`, unless the client asks for `raw` or FIM `suffix`.
            let useRaw = decoded.raw == true || decoded.suffix != nil
            let turns =
                (decoded.system.map { [BasaltEngineSession.Turn(role: "system", content: $0)] } ?? [])
                + [BasaltEngineSession.Turn(role: "user", content: decoded.prompt)]
            let genReq = makeGenerationRequest(
                useRaw ? .raw(decoded.prompt) : .turns(turns), suffix: decoded.suffix,
                images: decoded.images ?? [],
                controls: GenerationControls(
                    ollama: decoded.options, format: decoded.format,
                    logprobs: decoded.logprobs, topLogprobs: decoded.top_logprobs),
                thinking: thinking(ollama: decoded.think), session: session, profile: profile)
            let modelID = decoded.model ?? session.modelName

            if decoded.stream != false {
                let enc = AemiJSONBodyEncoder<OllamaGenerateResponse>()
                return .serverSentEvents { writer in
                    for try await event in session.streamGenerate(genReq) {
                        let chunk = OllamaGenerateResponse(
                            model: modelID,
                            response: event.piece,
                            thinking: event.reasoning.isEmpty ? nil : event.reasoning,
                            done: event.isDone,
                            done_reason: event.isDone ? (event.finishReason ?? "stop") : nil,
                            prompt_eval_count: event.isDone ? event.promptTokens : nil,
                            eval_count: event.isDone ? event.completionTokens : nil,
                            logprobs: event.logprobs.isEmpty ? nil : ChatLogprobs.tokens(event.logprobs))
                        if let bytes = try? enc.encode(chunk) {
                            var line = bytes
                            line.append(UInt8(ascii: "\n"))
                            try? await writer.write(line)
                        }
                    }
                }
            }

            let result = try await session.generate(genReq)
            return encodeJSON(
                OllamaGenerateResponse(
                    model: modelID, response: result.text,
                    thinking: result.reasoning.isEmpty ? nil : result.reasoning, done: true,
                    done_reason: result.finishReason,
                    prompt_eval_count: result.promptTokens,
                    eval_count: result.completionTokens,
                    logprobs: genReq.logprobs == nil ? nil : ChatLogprobs.tokens(result.logprobs)))
        } catch {
            return inferenceProblem(for: error)
        }
    }

    static func handleOllamaChat(
        request: HTTPRequest, body: RequestBody, registry: BasaltModelRegistry
    ) async -> ServerResponse {
        let decoded: OllamaChatRequest
        do {
            decoded = try await body.decode(
                using: AemiJSONBodyDecoder<OllamaChatRequest>(), for: request)
        } catch {
            return .problem(status: .badRequest, detail: "Invalid /api/chat payload.")
        }
        do {
            let (session, profile) = try await registry.session(for: decoded.model)
            let turns = decoded.messages.map { message in
                BasaltEngineSession.Turn(
                    role: message.role, content: message.content ?? "", reasoning: message.reasoning_content,
                    toolCalls: message.tool_calls ?? [], toolCallID: message.tool_call_id, name: message.name)
            }
            let genReq = makeGenerationRequest(
                .turns(turns), images: decoded.messages.flatMap(\.allImageSources),
                controls: GenerationControls(
                    ollama: decoded.options, format: decoded.format, tools: decoded.tools,
                    logprobs: decoded.logprobs, topLogprobs: decoded.top_logprobs),
                thinking: thinking(ollama: decoded.think), session: session, profile: profile)
            let modelID = decoded.model ?? session.modelName

            if decoded.stream != false {
                let enc = AemiJSONBodyEncoder<OllamaChatResponse>()
                return .serverSentEvents { writer in
                    for try await event in session.streamGenerate(genReq) {
                        let chunk = OllamaChatResponse(
                            model: modelID,
                            message: OllamaMessage(
                                content: event.piece, thinking: event.reasoning.isEmpty ? nil : event.reasoning,
                                toolCalls: event.toolCalls),
                            done: event.isDone,
                            done_reason: event.isDone ? (event.finishReason ?? "stop") : nil,
                            prompt_eval_count: event.isDone ? event.promptTokens : nil,
                            eval_count: event.isDone ? event.completionTokens : nil,
                            logprobs: event.logprobs.isEmpty ? nil : ChatLogprobs.tokens(event.logprobs))
                        if let bytes = try? enc.encode(chunk) {
                            var line = bytes
                            line.append(UInt8(ascii: "\n"))
                            try? await writer.write(line)
                        }
                    }
                }
            }

            let result = try await session.generate(genReq)
            return encodeJSON(
                OllamaChatResponse(
                    model: modelID,
                    message: OllamaMessage(
                        content: result.text, thinking: result.reasoning.isEmpty ? nil : result.reasoning,
                        toolCalls: result.toolCalls),
                    done: true, done_reason: result.finishReason,
                    prompt_eval_count: result.promptTokens,
                    eval_count: result.completionTokens,
                    logprobs: genReq.logprobs == nil ? nil : ChatLogprobs.tokens(result.logprobs)))
        } catch {
            return inferenceProblem(for: error)
        }
    }

    static func handleOllamaEmbed(
        request: HTTPRequest, body: RequestBody, registry: BasaltModelRegistry
    ) async -> ServerResponse {
        let decoded: OllamaEmbedRequest
        do {
            decoded = try await body.decode(
                using: AemiJSONBodyDecoder<OllamaEmbedRequest>(), for: request)
        } catch {
            return .problem(status: .badRequest, detail: "Invalid /api/embed payload.")
        }
        do {
            let (session, _) = try await registry.session(for: decoded.model)
            var vectors: [[Float]] = []
            for text in decoded.input.strings {
                let (vec, _) = try await session.embed(text)
                vectors.append(vec)
            }
            return encodeJSON(
                OllamaEmbedResponse(model: decoded.model ?? session.modelName, embeddings: vectors))
        } catch {
            return inferenceProblem(for: error)
        }
    }

    static func ollamaRoutes(session: BasaltEngineSession, registry: BasaltModelRegistry) -> RouteGroup {
        RouteGroup("/api") {
            Route.get("/tags") { _, _, _ in await handleOllamaTags(registry: registry) }
            Route.get("/ps") { _, _, _ in await handleOllamaPS(session: session, registry: registry) }
            Route.get("/version") { _, _, _ in handleOllamaVersion() }
            Route.post("/show") { request, body, _ in
                await handleOllamaShow(request: request, body: body, registry: registry)
            }
            Route.post("/generate") { request, body, _ in
                await handleOllamaGenerate(request: request, body: body, registry: registry)
            }
            Route.post("/chat") { request, body, _ in
                await handleOllamaChat(request: request, body: body, registry: registry)
            }
            Route.post("/embed") { request, body, _ in
                await handleOllamaEmbed(request: request, body: body, registry: registry)
            }
        }
    }
}
