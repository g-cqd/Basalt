import AemiJSON
import BasaltCore
import BasaltEngine
import Foundation
import HTTPCore
import HTTPServer

extension BasaltHTTPRouter {
    // MARK: - OpenAI Legacy /v1/completions

    static func handleTextCompletions(
        request: HTTPRequest,
        body: RequestBody,
        context: RequestContext,
        registry: BasaltModelRegistry
    ) async -> ServerResponse {
        let decoded: TextCompletionRequest
        do {
            decoded = try await body.decode(
                using: AemiJSONBodyDecoder<TextCompletionRequest>(), for: request)
        } catch {
            return .problem(status: .badRequest, detail: "Invalid /v1/completions payload.")
        }
        let resolved: (session: BasaltEngineSession, profile: BasaltModelRegistry.Profile?)
        do {
            resolved = try await registry.session(for: decoded.model)
        } catch {
            return modelNotFoundProblem(for: decoded.model)
        }
        let session = resolved.session
        let profile = resolved.profile

        let genReq = BasaltEngineSession.GenerationRequest(
            rawPrompt: decoded.prompt,
            maxTokens: decoded.max_tokens ?? profile?.defaultMaxTokens ?? 128,
            temperature: decoded.temperature ?? profile?.defaultTemperature ?? 0.0,
            topP: decoded.top_p,
            topK: decoded.top_k,
            minP: decoded.min_p,
            presencePenalty: decoded.presence_penalty ?? 0,
            frequencyPenalty: decoded.frequency_penalty ?? 0,
            repetitionPenalty: decoded.repetition_penalty ?? 1,
            seed: resolveRequestSeed(decoded.seed),
            stopStrings: decoded.stop?.strings ?? [],
            logitBias: parseLogitBias(decoded.logit_bias))
        let completionID = context.id.map { "cmpl-\($0)" } ?? "cmpl-basalt"
        let created = Int(Date().timeIntervalSince1970)
        let modelID = decoded.model ?? session.modelName

        if decoded.stream == true {
            return stampingSeed(
                genReq.seed,
                on: makeTextCompletionSSE(
                    session: session, request: genReq,
                    completionID: completionID, created: created, modelID: modelID))
        }

        do {
            let result = try await session.generate(genReq)
            return stampingSeed(
                result.seed,
                on: encodeJSON(
                    TextCompletionResponse(
                        id: completionID, object: "text_completion", created: created,
                        model: modelID,
                        choices: [
                            .init(index: 0, text: result.text, finish_reason: result.finishReason)
                        ],
                        usage: UsageStats(
                            prompt_tokens: result.promptTokens,
                            completion_tokens: result.completionTokens,
                            total_tokens: result.promptTokens + result.completionTokens,
                            cached_prefix_tokens: result.cachedPromptTokens))))
        } catch {
            return inferenceProblem(for: error)
        }
    }

    private static func makeTextCompletionSSE(
        session: BasaltEngineSession,
        request: BasaltEngineSession.GenerationRequest,
        completionID: String,
        created: Int,
        modelID: String
    ) -> ServerResponse {
        let chunkEncoder = AemiJSONBodyEncoder<TextCompletionResponse>()
        return .serverSentEvents { writer in
            let keepAlive = startSSEKeepAlive(writer: writer)
            defer { keepAlive.cancel() }
            for try await event in session.streamGenerate(request) {
                keepAlive.cancel()
                if !event.piece.isEmpty {
                    let chunk = TextCompletionResponse(
                        id: completionID, object: "text_completion", created: created,
                        model: modelID,
                        choices: [.init(index: 0, text: event.piece, finish_reason: nil)],
                        usage: nil)
                    if let payload = try? chunkEncoder.encode(chunk) {
                        try? await writer.write(sseFrame(payload))
                    }
                }
                if event.isDone {
                    let done = TextCompletionResponse(
                        id: completionID, object: "text_completion", created: created,
                        model: modelID,
                        choices: [
                            .init(
                                index: 0, text: "",
                                finish_reason: event.finishReason ?? "stop")
                        ],
                        usage: nil)
                    if let payload = try? chunkEncoder.encode(done) {
                        try? await writer.write(sseFrame(payload))
                    }
                }
            }
            try? await writer.write(Array("data: [DONE]\n\n".utf8))
        }
    }

    // MARK: - Anthropic /v1/messages

    static func handleAnthropicMessages(
        request: HTTPRequest,
        body: RequestBody,
        context: RequestContext,
        registry: BasaltModelRegistry
    ) async -> ServerResponse {
        let decoded: AnthropicMessagesRequest
        do {
            decoded = try await body.decode(
                using: AemiJSONBodyDecoder<AnthropicMessagesRequest>(), for: request)
        } catch {
            return .problem(status: .badRequest, detail: "Invalid /v1/messages payload.")
        }
        let resolved: (session: BasaltEngineSession, profile: BasaltModelRegistry.Profile?)
        do {
            resolved = try await registry.session(for: decoded.model)
        } catch {
            return modelNotFoundProblem(for: decoded.model)
        }
        let session = resolved.session
        let genReq = buildAnthropicRequest(decoded, profile: resolved.profile)
        let msgID = context.id.map { "msg_\($0)" } ?? "msg_basalt"
        let modelID = decoded.model ?? session.modelName

        if decoded.stream == true {
            return stampingSeed(
                genReq.seed,
                on: makeAnthropicSSE(
                    session: session, request: genReq, messageID: msgID, modelID: modelID))
        }

        do {
            let result = try await session.generate(genReq)
            return stampingSeed(
                result.seed,
                on: encodeJSON(buildAnthropicResponse(result, id: msgID, modelID: modelID)))
        } catch {
            return inferenceProblem(for: error)
        }
    }

    private static func buildAnthropicRequest(
        _ decoded: AnthropicMessagesRequest,
        profile: BasaltModelRegistry.Profile? = nil
    ) -> BasaltEngineSession.GenerationRequest {
        var turns: [(String, String)] = []
        if let prefix = profile?.systemPrefix {
            turns.append(("system", prefix))
        }
        if let system = decoded.system {
            let text = system.renderedText
            if !text.isEmpty { turns.append(("system", text)) }
        }
        var images: [String] = []
        for msg in decoded.messages {
            turns.append((msg.role, msg.content.renderedText))
            images.append(contentsOf: msg.content.imageSources)
        }
        let openAITools: [ToolDefinitionWire] = (decoded.tools ?? [])
            .map { tool in
                ToolDefinitionWire(
                    type: "function",
                    function: ToolDefinitionWire.FunctionSpec(
                        name: tool.name, description: tool.description, parameters: tool.input_schema))
            }
        return BasaltEngineSession.GenerationRequest(
            messages: turns,
            maxTokens: decoded.max_tokens,
            temperature: decoded.temperature ?? profile?.defaultTemperature ?? 0.0,
            topP: decoded.top_p,
            topK: decoded.top_k,
            seed: resolveRequestSeed(nil),
            stopStrings: decoded.stop_sequences ?? [],
            tools: openAITools,
            imageSources: images)
    }

    private static func buildAnthropicResponse(
        _ result: BasaltEngineSession.GenerationResult,
        id: String,
        modelID: String
    ) -> AnthropicMessagesResponse {
        var blocks: [AnthropicContentBlockOut] = []
        if !result.text.isEmpty {
            blocks.append(
                AnthropicContentBlockOut(
                    type: "text", text: result.text, id: nil, name: nil, input: nil))
        }
        for call in result.toolCalls {
            let parsedInput: RawJSONValue =
                if let data = call.function.arguments.data(using: .utf8),
                    let val = try? Foundation.JSONDecoder().decode(RawJSONValue.self, from: data)
                {
                    val
                } else {
                    .object([:])
                }
            blocks.append(
                AnthropicContentBlockOut(
                    type: "tool_use", text: nil, id: call.id, name: call.function.name,
                    input: parsedInput))
        }
        let stopReason: String =
            switch result.finishReason {
                case "tool_calls": "tool_use"
                case "length": "max_tokens"
                default: "end_turn"
            }
        return AnthropicMessagesResponse(
            id: id, type: "message", role: "assistant", model: modelID,
            content: blocks, stop_reason: stopReason,
            usage: AnthropicUsageOut(
                input_tokens: result.promptTokens,
                output_tokens: result.completionTokens,
                cache_read_input_tokens: result.cachedPromptTokens > 0
                    ? result.cachedPromptTokens : nil))
    }

    private struct AnthropicMessageStart: Encodable, Sendable {
        let type = "message_start"
        let message: Stub
        struct Stub: Encodable, Sendable {
            let id: String
            let type = "message"
            let role = "assistant"
            let model: String
            let content: [String] = []
        }
    }

    private struct AnthropicBlockStart: Encodable, Sendable {
        let type = "content_block_start"
        let index = 0
        let content_block = Stub()
        struct Stub: Encodable, Sendable {
            let type = "text"
            let text = ""
        }
    }

    private struct AnthropicTextDelta: Encodable, Sendable {
        let type = "content_block_delta"
        let index = 0
        let delta: Delta
        struct Delta: Encodable, Sendable {
            let type = "text_delta"
            let text: String
        }
    }

    private struct AnthropicBlockStop: Encodable, Sendable {
        let type = "content_block_stop"
        let index = 0
    }

    private struct AnthropicMessageDelta: Encodable, Sendable {
        let type = "message_delta"
        let delta: Delta
        let usage: Usage
        struct Delta: Encodable, Sendable { let stop_reason: String }
        struct Usage: Encodable, Sendable { let output_tokens: Int }
    }

    private struct AnthropicMessageStop: Encodable, Sendable { let type = "message_stop" }

    private static func makeAnthropicSSE(
        session: BasaltEngineSession,
        request: BasaltEngineSession.GenerationRequest,
        messageID: String,
        modelID: String
    ) -> ServerResponse {
        .serverSentEvents { writer in
            let keepAlive = startSSEKeepAlive(writer: writer)
            defer { keepAlive.cancel() }
            if let bytes = try? AemiJSONBodyEncoder<AnthropicMessageStart>()
                .encode(
                    AnthropicMessageStart(message: .init(id: messageID, model: modelID)))
            {
                try? await writer.write(sseFrame(bytes, event: "message_start"))
            }
            if let bytes = try? AemiJSONBodyEncoder<AnthropicBlockStart>()
                .encode(AnthropicBlockStart())
            {
                try? await writer.write(sseFrame(bytes, event: "content_block_start"))
            }
            let deltaEnc = AemiJSONBodyEncoder<AnthropicTextDelta>()
            var outputTokens = 0
            var stopReason = "end_turn"
            for try await event in session.streamGenerate(request) {
                keepAlive.cancel()
                if !event.piece.isEmpty,
                    let bytes = try? deltaEnc.encode(
                        AnthropicTextDelta(delta: .init(text: event.piece)))
                {
                    try? await writer.write(sseFrame(bytes, event: "content_block_delta"))
                }
                if event.isDone {
                    outputTokens = event.completionTokens
                    stopReason =
                        event.finishReason == "length"
                        ? "max_tokens"
                        : event.finishReason == "tool_calls" ? "tool_use" : "end_turn"
                }
            }
            if let bytes = try? AemiJSONBodyEncoder<AnthropicBlockStop>()
                .encode(AnthropicBlockStop())
            {
                try? await writer.write(sseFrame(bytes, event: "content_block_stop"))
            }
            if let bytes = try? AemiJSONBodyEncoder<AnthropicMessageDelta>()
                .encode(
                    AnthropicMessageDelta(
                        delta: .init(stop_reason: stopReason),
                        usage: .init(output_tokens: outputTokens)))
            {
                try? await writer.write(sseFrame(bytes, event: "message_delta"))
            }
            if let bytes = try? AemiJSONBodyEncoder<AnthropicMessageStop>()
                .encode(AnthropicMessageStop())
            {
                try? await writer.write(sseFrame(bytes, event: "message_stop"))
            }
        }
    }
}
