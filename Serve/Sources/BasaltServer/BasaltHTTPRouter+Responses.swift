import AemiJSON
import BasaltEngine
import Foundation
import HTTPCore
import HTTPServer

/// OpenAI `POST /v1/responses` handler (non-streaming JSON and SSE streaming).
extension BasaltHTTPRouter {
    static func handleResponses(
        request: HTTPRequest, body: RequestBody, context: RequestContext,
        registry: BasaltModelRegistry
    ) async -> ServerResponse {
        let decoded: OpenAIResponsesRequest
        do {
            decoded = try await body.decode(
                using: AemiJSONBodyDecoder<OpenAIResponsesRequest>(), for: request)
        } catch {
            return .problem(status: .badRequest, detail: "Invalid /v1/responses payload.")
        }
        let controls = makeResponsesControls(decoded)
        if let problem = controls.validateToolChoice() {
            return .problem(status: .badRequest, detail: problem)
        }
        let resolved: (session: BasaltEngineSession, profile: BasaltModelRegistry.Profile?)
        do {
            let hit = try await registry.session(for: decoded.model)
            resolved = (hit.session, hit.profile)
        } catch {
            return modelNotFoundProblem(for: decoded.model)
        }

        let session = resolved.session
        let (turns, images) = responsesTurnsAndImages(decoded)
        let genReq = makeGenerationRequest(
            .turns(turns), images: images, controls: controls,
            thinking: decoded.reasoning?.thinking ?? (.automatic, nil),
            session: session, profile: resolved.profile)
        let responseID = context.id.map { "resp_\($0)" } ?? "resp_basalt"
        let createdAt = Int(Date().timeIntervalSince1970)
        let modelID = decoded.model ?? session.modelName

        if decoded.stream == true {
            return stampingSeed(
                genReq.seed,
                on: makeResponsesSSE(
                    session: session, request: genReq, responseID: responseID,
                    createdAt: createdAt, modelID: modelID))
        }

        do {
            let result = try await session.generate(genReq)
            let summary = ResponsesSummary(
                text: result.text, reasoning: result.reasoning, toolCalls: result.toolCalls,
                promptTokens: result.promptTokens, cachedTokens: result.cachedPromptTokens,
                completionTokens: result.completionTokens, reasoningTokens: result.reasoningTokens,
                finishReason: result.finishReason)
            return stampingSeed(
                result.seed,
                on: encodeJSON(buildResponsesOutput(summary, id: responseID, createdAt: createdAt, modelID: modelID)))
        } catch {
            return inferenceProblem(for: error)
        }
    }

    static func makeResponsesControls(_ request: OpenAIResponsesRequest) -> GenerationControls {
        let tools = (request.tools ?? []).compactMap(\.engineTool)
        return GenerationControls(
            maxTokens: request.max_output_tokens, temperature: request.temperature,
            topP: request.top_p, topK: request.top_k, minP: request.min_p,
            presencePenalty: request.presence_penalty, frequencyPenalty: request.frequency_penalty,
            repetitionPenalty: request.repetition_penalty, seed: request.seed,
            stop: request.stop?.strings ?? [], jsonSchema: request.text?.jsonSchema,
            tools: tools, toolChoice: request.tool_choice?.engineChoice ?? .auto)
    }

    static func responsesTurnsAndImages(
        _ request: OpenAIResponsesRequest
    ) -> (turns: [BasaltEngineSession.Turn], images: [String]) {
        var turns: [BasaltEngineSession.Turn] = []
        var images: [String] = []
        if let instructions = request.instructions, !instructions.isEmpty {
            turns.append(.init(role: "system", content: instructions))
        }
        switch request.input {
            case .text(let prompt):
                turns.append(.init(role: "user", content: prompt))
            case .items(let items):
                for item in items {
                    switch item.type {
                        case "function_call":
                            guard let name = item.name else { continue }
                            let call = ToolCallWire(
                                id: item.call_id ?? "",
                                function: ToolFunctionWire(name: name, arguments: item.arguments ?? "{}"))
                            turns.append(.init(role: "assistant", content: "", toolCalls: [call]))
                        case "function_call_output":
                            turns.append(
                                .init(
                                    role: "tool", content: item.output ?? "",
                                    toolCallID: item.call_id))
                        default:
                            let role = item.role == "developer" ? "system" : (item.role ?? "user")
                            turns.append(.init(role: role, content: item.content?.renderedText ?? ""))
                            if let content = item.content { images.append(contentsOf: content.imageSources) }
                    }
                }
        }
        // Populate tool names on `function_call_output` turns from matching prior `function_call` items.
        let names = Dictionary(
            turns.flatMap(\.toolCalls).map { ($0.id, $0.function.name) }, uniquingKeysWith: { first, _ in first })
        for index in turns.indices where turns[index].role == "tool" && turns[index].name == nil {
            turns[index].name = turns[index].toolCallID.flatMap { names[$0] }
        }
        return (turns, images)
    }

    private struct ResponsesSummary {
        let text: String
        let reasoning: String
        let toolCalls: [ToolCallWire]
        let promptTokens: Int
        let cachedTokens: Int
        let completionTokens: Int
        let reasoningTokens: Int
        let finishReason: String
    }

    private static func buildResponsesOutput(
        _ result: ResponsesSummary, id: String, createdAt: Int, modelID: String
    ) -> OpenAIResponsesResponse {
        var items: [ResponsesOutputItem] = []
        if !result.reasoning.isEmpty {
            items.append(
                ResponsesOutputItem(
                    id: "rs_\(id)", type: "reasoning", status: "completed", role: nil, content: nil,
                    summary: [.init(type: "summary_text", text: result.reasoning)],
                    call_id: nil, name: nil, arguments: nil))
        }
        if !result.text.isEmpty || result.toolCalls.isEmpty {
            items.append(
                ResponsesOutputItem(
                    id: "msg_\(id)", type: "message", status: "completed", role: "assistant",
                    content: [.init(type: "output_text", text: result.text)],
                    summary: nil, call_id: nil, name: nil, arguments: nil))
        }
        for (idx, call) in result.toolCalls.enumerated() {
            items.append(
                ResponsesOutputItem(
                    id: "fc_\(id)_\(idx)", type: "function_call", status: "completed", role: nil,
                    content: nil, summary: nil,
                    call_id: call.id.isEmpty ? "call_\(idx)" : call.id,
                    name: call.function.name, arguments: call.function.arguments))
        }
        let status = result.finishReason == "length" ? "incomplete" : "completed"
        let usage = ResponsesUsage(
            input_tokens: result.promptTokens,
            input_tokens_details: .init(cached_tokens: result.cachedTokens),
            output_tokens: result.completionTokens,
            output_tokens_details: .init(reasoning_tokens: result.reasoningTokens),
            total_tokens: result.promptTokens + result.completionTokens)
        return OpenAIResponsesResponse(
            id: id, object: "response", created_at: createdAt, status: status, model: modelID,
            output: items, output_text: result.text, usage: usage)
    }

    private struct ResponseLifecycleEvent: Encodable, Sendable {
        let type: String
        let response: OpenAIResponsesResponse
    }

    private struct TextDeltaEvent: Encodable, Sendable {
        let type: String
        let item_id: String
        let output_index: Int
        let content_index: Int
        let delta: String
    }

    private static func makeResponsesSSE(
        session: BasaltEngineSession,
        request: BasaltEngineSession.GenerationRequest,
        responseID: String,
        createdAt: Int,
        modelID: String
    ) -> ServerResponse {
        .serverSentEvents { writer in
            let keepAlive = startSSEKeepAlive(writer: writer)
            defer { keepAlive.cancel() }
            let initial = OpenAIResponsesResponse(
                id: responseID, object: "response", created_at: createdAt, status: "in_progress",
                model: modelID, output: [], output_text: "",
                usage: ResponsesUsage(
                    input_tokens: 0, input_tokens_details: .init(cached_tokens: 0),
                    output_tokens: 0, output_tokens_details: .init(reasoning_tokens: 0), total_tokens: 0))
            if let data = try? AemiJSONBodyEncoder<ResponseLifecycleEvent>()
                .encode(.init(type: "response.created", response: initial))
            {
                try? await writer.write(sseFrame(data, event: "response.created"))
            }

            var textPieces: [String] = []
            var reasoningPieces: [String] = []
            var toolCalls: [ToolCallWire] = []
            var promptTokens = 0
            var cachedTokens = 0
            var completionTokens = 0
            var reasoningTokens = 0
            var finishReason = "stop"
            let msgID = "msg_\(responseID)"
            let rsID = "rs_\(responseID)"
            let deltaEncoder = AemiJSONBodyEncoder<TextDeltaEvent>()

            for try await event in session.streamGenerate(request) {
                keepAlive.cancel()
                if !event.reasoning.isEmpty {
                    reasoningPieces.append(event.reasoning)
                    let payload = TextDeltaEvent(
                        type: "response.reasoning_summary_text.delta", item_id: rsID,
                        output_index: 0, content_index: 0, delta: event.reasoning)
                    if let data = try? deltaEncoder.encode(payload) {
                        try? await writer.write(sseFrame(data, event: "response.reasoning_summary_text.delta"))
                    }
                }
                if !event.piece.isEmpty {
                    textPieces.append(event.piece)
                    let payload = TextDeltaEvent(
                        type: "response.output_text.delta", item_id: msgID,
                        output_index: reasoningPieces.isEmpty ? 0 : 1, content_index: 0, delta: event.piece)
                    if let data = try? deltaEncoder.encode(payload) {
                        try? await writer.write(sseFrame(data, event: "response.output_text.delta"))
                    }
                }
                if event.isDone {
                    promptTokens = event.promptTokens
                    cachedTokens = event.cachedPromptTokens
                    completionTokens = event.completionTokens
                    reasoningTokens = event.reasoningTokens
                    finishReason = event.finishReason ?? "stop"
                    toolCalls = event.toolCalls
                }
            }

            let assembled = ResponsesSummary(
                text: textPieces.joined(), reasoning: reasoningPieces.joined(), toolCalls: toolCalls,
                promptTokens: promptTokens, cachedTokens: cachedTokens,
                completionTokens: completionTokens, reasoningTokens: reasoningTokens,
                finishReason: finishReason)
            let final = buildResponsesOutput(assembled, id: responseID, createdAt: createdAt, modelID: modelID)
            if let data = try? AemiJSONBodyEncoder<ResponseLifecycleEvent>()
                .encode(.init(type: "response.completed", response: final))
            {
                try? await writer.write(sseFrame(data, event: "response.completed"))
            }
        }
    }
}
