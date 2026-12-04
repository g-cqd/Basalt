import AemiJSON
import BasaltCore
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
    public let system: String?
    public let images: [String]?
    public let stream: Bool?
    public let options: OllamaOptions?
}

public struct OllamaChatRequest: Decodable, Sendable {
    public let model: String?
    public let messages: [ChatMessage]
    public let stream: Bool?
    public let options: OllamaOptions?
}

public struct OllamaOptions: Decodable, Sendable {
    public let num_predict: Int?
    public let temperature: Float?
    public let top_p: Float?
    public let top_k: Int?
    public let min_p: Float?
    public let repeat_penalty: Float?
    public let seed: UInt64?
    public let stop: [String]?
}

public struct OllamaGenerateResponse: Encodable, Sendable {
    public let model: String
    public let response: String
    public let done: Bool
    public let done_reason: String?
    public let prompt_eval_count: Int?
    public let eval_count: Int?
}

public struct OllamaChatResponse: Encodable, Sendable {
    public let model: String
    public let message: ChatMessage
    public let done: Bool
    public let done_reason: String?
    public let prompt_eval_count: Int?
    public let eval_count: Int?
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
            using: AemiJSONDecoder(OllamaShowRequest.self), for: request)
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
            return .problem(status: .notFound, detail: String(describing: error))
        }
    }

    static func handleOllamaGenerate(
        request: HTTPRequest, body: RequestBody, registry: BasaltModelRegistry
    ) async -> ServerResponse {
        let decoded: OllamaGenerateRequest
        do {
            decoded = try await body.decode(
                using: AemiJSONDecoder(OllamaGenerateRequest.self), for: request)
        } catch {
            return .problem(status: .badRequest, detail: "Invalid /api/generate payload.")
        }
        do {
            let (session, profile) = try await registry.session(for: decoded.model)
            let opts = decoded.options
            let genReq = BasaltEngineSession.GenerationRequest(
                messages: decoded.system.map { [("system", $0), ("user", decoded.prompt)] } ?? [],
                rawPrompt: decoded.system == nil ? decoded.prompt : nil,
                maxTokens: opts?.num_predict ?? profile?.defaultMaxTokens ?? 256,
                temperature: opts?.temperature ?? profile?.defaultTemperature ?? 0.0,
                topP: opts?.top_p,
                topK: opts?.top_k,
                minP: opts?.min_p,
                repetitionPenalty: opts?.repeat_penalty ?? 1.0,
                seed: opts?.seed ?? 0,
                stopStrings: opts?.stop ?? [],
                imageSources: decoded.images ?? [])
            let modelID = decoded.model ?? session.modelName

            if decoded.stream != false {
                let enc = AemiJSONEncoder(OllamaGenerateResponse.self)
                return .serverSentEvents { writer in
                    for try await event in session.streamGenerate(genReq) {
                        let chunk = OllamaGenerateResponse(
                            model: modelID,
                            response: event.piece,
                            done: event.isDone,
                            done_reason: event.isDone ? (event.finishReason ?? "stop") : nil,
                            prompt_eval_count: event.isDone ? event.promptTokens : nil,
                            eval_count: event.isDone ? event.completionTokens : nil)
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
                    model: modelID, response: result.text, done: true,
                    done_reason: result.finishReason,
                    prompt_eval_count: result.promptTokens,
                    eval_count: result.completionTokens))
        } catch {
            return .problem(status: .internalServerError, detail: String(describing: error))
        }
    }

    static func handleOllamaChat(
        request: HTTPRequest, body: RequestBody, registry: BasaltModelRegistry
    ) async -> ServerResponse {
        let decoded: OllamaChatRequest
        do {
            decoded = try await body.decode(
                using: AemiJSONDecoder(OllamaChatRequest.self), for: request)
        } catch {
            return .problem(status: .badRequest, detail: "Invalid /api/chat payload.")
        }
        do {
            let (session, profile) = try await registry.session(for: decoded.model)
            let opts = decoded.options
            var turns = decoded.messages.map { ($0.role, $0.content ?? "") }
            let images = decoded.messages.flatMap(\.allImageSources)
            if let prefix = profile?.systemPrefix {
                turns.insert(("system", prefix), at: 0)
            }
            let genReq = BasaltEngineSession.GenerationRequest(
                messages: turns,
                maxTokens: opts?.num_predict ?? profile?.defaultMaxTokens ?? 256,
                temperature: opts?.temperature ?? profile?.defaultTemperature ?? 0.0,
                topP: opts?.top_p,
                topK: opts?.top_k,
                minP: opts?.min_p,
                repetitionPenalty: opts?.repeat_penalty ?? 1.0,
                seed: opts?.seed ?? 0,
                stopStrings: opts?.stop ?? [],
                imageSources: images)
            let modelID = decoded.model ?? session.modelName

            if decoded.stream != false {
                let enc = AemiJSONEncoder(OllamaChatResponse.self)
                return .serverSentEvents { writer in
                    for try await event in session.streamGenerate(genReq) {
                        let chunk = OllamaChatResponse(
                            model: modelID,
                            message: ChatMessage(role: "assistant", content: event.piece),
                            done: event.isDone,
                            done_reason: event.isDone ? (event.finishReason ?? "stop") : nil,
                            prompt_eval_count: event.isDone ? event.promptTokens : nil,
                            eval_count: event.isDone ? event.completionTokens : nil)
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
                    message: ChatMessage(role: "assistant", content: result.text),
                    done: true, done_reason: result.finishReason,
                    prompt_eval_count: result.promptTokens,
                    eval_count: result.completionTokens))
        } catch {
            return .problem(status: .internalServerError, detail: String(describing: error))
        }
    }

    static func handleOllamaEmbed(
        request: HTTPRequest, body: RequestBody, registry: BasaltModelRegistry
    ) async -> ServerResponse {
        let decoded: OllamaEmbedRequest
        do {
            decoded = try await body.decode(
                using: AemiJSONDecoder(OllamaEmbedRequest.self), for: request)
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
            return .problem(status: .internalServerError, detail: String(describing: error))
        }
    }
}
