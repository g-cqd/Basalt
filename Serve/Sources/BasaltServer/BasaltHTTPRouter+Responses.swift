import AemiJSON
import BasaltEngine
import Foundation
import HTTPCore
import HTTPServer

/// OpenAI `POST /v1/responses` handler (non-streaming JSON and SSE streaming).
extension BasaltHTTPRouter {
    static func handleResponses(
        request: HTTPRequest, body: RequestBody, context: RequestContext,
        registry: BasaltModelRegistry, store: ResponsesStore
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

        var priorTurns: [BasaltEngineSession.Turn] = []
        if let prevID = decoded.previous_response_id, !prevID.isEmpty {
            guard let previous = store.lookup(prevID) else {
                return .problem(status: .notFound, detail: "Unknown previous_response_id '\(prevID)'.")
            }
            priorTurns = previous.turns
        }
        let session = resolved.session
        let (incomingTurns, images) = responsesTurnsAndImages(decoded)
        let turns = mergePriorTurns(priorTurns, with: incomingTurns, replaceInstructions: decoded.instructions != nil)
        let shouldStore = decoded.store != false
        let genReq = makeGenerationRequest(
            .turns(turns), images: images, controls: controls,
            thinking: decoded.reasoning?.thinking ?? (.automatic, nil),
            session: session, profile: resolved.profile)
        let responseID = context.id.map { "resp_\($0)" } ?? "resp_\(UUID().uuidString.lowercased())"
        let createdAt = Int(Date().timeIntervalSince1970)
        let modelID = decoded.model ?? session.modelName

        if decoded.stream == true {
            let sse = ResponsesSSEContext(
                responseID: responseID, createdAt: createdAt, modelID: modelID,
                turns: turns, store: shouldStore ? store : nil)
            return stampingSeed(genReq.seed, on: makeResponsesSSE(session: session, request: genReq, sse: sse))
        }

        do {
            let result = try await session.generate(genReq)
            let summary = ResponsesSummary(
                text: result.text, reasoning: result.reasoning, toolCalls: result.toolCalls,
                promptTokens: result.promptTokens, cachedTokens: result.cachedPromptTokens,
                completionTokens: result.completionTokens, reasoningTokens: result.reasoningTokens,
                finishReason: result.finishReason)
            let payload = buildResponsesOutput(summary, id: responseID, createdAt: createdAt, modelID: modelID)
            if shouldStore {
                let updated = turns + [assistantTurn(from: summary)]
                store.save(id: responseID, response: payload, turns: updated)
            }
            return stampingSeed(result.seed, on: encodeJSON(payload))
        } catch {
            return inferenceProblem(for: error)
        }
    }

    static func handleGetResponse(id: String, store: ResponsesStore) -> ServerResponse {
        guard let entry = store.lookup(id) else {
            return .problem(status: .notFound, detail: "Response '\(id)' not found.")
        }
        return encodeJSON(entry.response)
    }

    private struct DeletedResponse: Encodable, Sendable {
        let id: String
        let object: String
        let deleted: Bool
    }

    static func handleDeleteResponse(id: String, store: ResponsesStore) -> ServerResponse {
        guard store.delete(id) else {
            return .problem(status: .notFound, detail: "Response '\(id)' not found.")
        }
        return encodeJSON(DeletedResponse(id: id, object: "response.deleted", deleted: true))
    }

    private static func mergePriorTurns(
        _ prior: [BasaltEngineSession.Turn],
        with incoming: [BasaltEngineSession.Turn],
        replaceInstructions: Bool
    ) -> [BasaltEngineSession.Turn] {
        guard !prior.isEmpty else { return incoming }
        var base = prior
        if replaceInstructions, base.first?.role == "system" { base.removeFirst() }
        if let first = incoming.first, first.role == "system" {
            return [first] + base + incoming.dropFirst()
        }
        return base + incoming
    }

    private static func assistantTurn(from summary: ResponsesSummary) -> BasaltEngineSession.Turn {
        BasaltEngineSession.Turn(
            role: "assistant", content: summary.text,
            reasoning: summary.reasoning.isEmpty ? nil : summary.reasoning,
            toolCalls: summary.toolCalls)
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

    private struct OutputItemEvent: Encodable, Sendable {
        let type: String
        let output_index: Int
        let item: ResponsesOutputItem
    }

    private struct FunctionArgsDeltaEvent: Encodable, Sendable {
        let type: String
        let item_id: String
        let output_index: Int
        let delta: String
    }

    private struct FunctionArgsDoneEvent: Encodable, Sendable {
        let type: String
        let item_id: String
        let output_index: Int
        let arguments: String
    }

    private static func emitToolCallSSE(
        _ calls: [ToolCallWire], responseID: String, baseIndex: Int, writer: any ResponseBodyWriter
    ) async {
        let itemEnc = AemiJSONBodyEncoder<OutputItemEvent>()
        let deltaEnc = AemiJSONBodyEncoder<FunctionArgsDeltaEvent>()
        let doneEnc = AemiJSONBodyEncoder<FunctionArgsDoneEvent>()
        for (idx, call) in calls.enumerated() {
            let itemID = "fc_\(responseID)_\(idx)"
            let outIdx = baseIndex + idx
            let callID = call.id.isEmpty ? "call_\(idx)" : call.id
            let opening = ResponsesOutputItem(
                id: itemID, type: "function_call", status: "in_progress", role: nil, content: nil, summary: nil,
                call_id: callID, name: call.function.name, arguments: "")
            if let data = try? itemEnc.encode(
                .init(type: "response.output_item.added", output_index: outIdx, item: opening))
            {
                try? await writer.write(sseFrame(data, event: "response.output_item.added"))
            }
            if let data = try? deltaEnc.encode(
                .init(
                    type: "response.function_call_arguments.delta", item_id: itemID, output_index: outIdx,
                    delta: call.function.arguments))
            {
                try? await writer.write(sseFrame(data, event: "response.function_call_arguments.delta"))
            }
            if let data = try? doneEnc.encode(
                .init(
                    type: "response.function_call_arguments.done", item_id: itemID, output_index: outIdx,
                    arguments: call.function.arguments))
            {
                try? await writer.write(sseFrame(data, event: "response.function_call_arguments.done"))
            }
            let finished = ResponsesOutputItem(
                id: itemID, type: "function_call", status: "completed", role: nil, content: nil, summary: nil,
                call_id: callID, name: call.function.name, arguments: call.function.arguments)
            if let data = try? itemEnc.encode(
                .init(type: "response.output_item.done", output_index: outIdx, item: finished))
            {
                try? await writer.write(sseFrame(data, event: "response.output_item.done"))
            }
        }
    }

    private struct ResponsesSSEContext: Sendable {
        let responseID: String
        let createdAt: Int
        let modelID: String
        let turns: [BasaltEngineSession.Turn]
        let store: ResponsesStore?
    }

    private static func makeResponsesSSE(
        session: BasaltEngineSession,
        request: BasaltEngineSession.GenerationRequest,
        sse: ResponsesSSEContext
    ) -> ServerResponse {
        .serverSentEvents { writer in
            let keepAlive = startSSEKeepAlive(writer: writer)
            defer { keepAlive.cancel() }
            let initial = OpenAIResponsesResponse(
                id: sse.responseID, object: "response", created_at: sse.createdAt, status: "in_progress",
                model: sse.modelID, output: [], output_text: "",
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
            let msgID = "msg_\(sse.responseID)"
            let rsID = "rs_\(sse.responseID)"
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
            if !toolCalls.isEmpty {
                let baseIdx = (reasoningPieces.isEmpty ? 0 : 1) + (textPieces.isEmpty ? 0 : 1)
                await emitToolCallSSE(toolCalls, responseID: sse.responseID, baseIndex: baseIdx, writer: writer)
            }
            let final = buildResponsesOutput(
                assembled, id: sse.responseID, createdAt: sse.createdAt, modelID: sse.modelID)
            if let store = sse.store {
                store.save(id: sse.responseID, response: final, turns: sse.turns + [assistantTurn(from: assembled)])
            }
            if let data = try? AemiJSONBodyEncoder<ResponseLifecycleEvent>()
                .encode(.init(type: "response.completed", response: final))
            {
                try? await writer.write(sseFrame(data, event: "response.completed"))
            }
        }
    }
}
