import AemiHTTP
import BasaltEngine
import Foundation

/// `POST /v1/score`: how likely the model finds `continuation` as the reply to `messages` (or after a raw `prompt`).
///
/// The reply is scored where the model would start writing it: after the chat template's generation prompt, with
/// `enable_thinking` (top level or in `chat_template_kwargs`) choosing which one. Nothing is generated; the response
/// gives every continuation token's natural-log probability and whether it was the model's top choice.
public struct ScoreRequest: Decodable, Sendable {
    public let model: String?
    public let messages: [ChatMessage]?
    public let prompt: String?
    public let continuation: String
    public let enable_thinking: Bool?
    public let chat_template_kwargs: ChatTemplateKwargsWire?
}

public struct ScoreResponse: Encodable, Sendable {
    public let object: String
    public let model: String
    public let prompt_tokens: Int
    public let tokens: [String]
    public let token_ids: [Int]
    public let token_logprobs: [Float]
    public let greedy: [Bool]
    public let sum_logprob: Float
    public let mean_logprob: Float
}

extension BasaltHTTPRouter {
    static func handleScore(
        request: HTTPRequest, body: RequestBody, registry: BasaltModelRegistry
    ) async -> ServerResponse {
        let decoded: ScoreRequest
        do {
            decoded = try await body.decode(using: AemiJSONBodyDecoder<ScoreRequest>(), for: request)
        } catch {
            return .problem(status: .badRequest, detail: "Invalid /v1/score payload.")
        }
        guard (decoded.messages?.isEmpty == false) != (decoded.prompt != nil) else {
            return .problem(status: .badRequest, detail: "Give either `messages` or `prompt`, not both or neither.")
        }
        guard !decoded.continuation.isEmpty else {
            return .problem(status: .badRequest, detail: "`continuation` is empty: there is nothing to score.")
        }
        let session: BasaltEngineSession
        do {
            session = try await registry.session(for: decoded.model).session
        } catch {
            return modelNotFoundProblem(for: decoded.model)
        }
        let flag = decoded.chat_template_kwargs?.enable_thinking ?? decoded.enable_thinking
        let thinking: BasaltEngineSession.ThinkingMode = flag.map { $0 ? .enabled : .disabled } ?? .automatic
        let turns = (decoded.messages ?? [])
            .map { message in
                BasaltEngineSession.Turn(
                    role: message.role, content: message.content ?? "", reasoning: message.reasoning_content,
                    toolCalls: message.tool_calls ?? [], toolCallID: message.tool_call_id, name: message.name)
            }
        let generation = BasaltEngineSession.GenerationRequest(
            turns: turns, rawPrompt: decoded.prompt, maxTokens: 1, thinking: thinking)
        do {
            let scored = try await session.score(generation, continuation: decoded.continuation)
            return encodeJSON(
                ScoreResponse(
                    object: "score", model: session.modelName, prompt_tokens: scored.promptTokens,
                    tokens: scored.pieces, token_ids: scored.tokens, token_logprobs: scored.logprobs,
                    greedy: scored.greedy, sum_logprob: scored.sum, mean_logprob: scored.mean))
        } catch {
            return .problem(status: .unprocessableContent, detail: "Scoring failed: \(error)")
        }
    }
}
