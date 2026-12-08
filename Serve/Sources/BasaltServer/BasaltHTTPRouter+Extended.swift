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
        // Only thinking the request sets: a profile does not turn a raw prompt into a templated one.
        let genReq = makeGenerationRequest(
            .raw(decoded.prompt), controls: GenerationControls(decoded), thinking: thinking(of: decoded),
            session: session, profile: profile)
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
                            .init(
                                index: 0, text: result.text, finish_reason: result.finishReason,
                                reasoning_content: result.reasoning.isEmpty ? nil : result.reasoning,
                                logprobs: genReq.logprobs == nil ? nil : TextLogprobs(result.logprobs))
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
            var offset = 0
            for try await event in session.streamGenerate(request) {
                keepAlive.cancel()
                if !event.logprobs.isEmpty {
                    var choice = TextCompletionChoice(index: 0, text: "", finish_reason: nil)
                    choice.logprobs = TextLogprobs(event.logprobs, startingAt: offset)
                    offset += event.logprobs.reduce(0) { $0 + $1.text.count }
                    let chunk = TextCompletionResponse(
                        id: completionID, object: "text_completion", created: created,
                        model: modelID, choices: [choice], usage: nil)
                    if let payload = try? chunkEncoder.encode(chunk) {
                        try? await writer.write(sseFrame(payload))
                    }
                }
                if !event.piece.isEmpty || !event.reasoning.isEmpty {
                    let choice = TextCompletionChoice(
                        index: 0, text: event.piece, finish_reason: nil,
                        reasoning_content: event.reasoning.isEmpty ? nil : event.reasoning)
                    let chunk = TextCompletionResponse(
                        id: completionID, object: "text_completion", created: created,
                        model: modelID, choices: [choice], usage: nil)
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
        let genReq = buildAnthropicRequest(decoded, session: session, profile: resolved.profile)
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
        session: BasaltEngineSession,
        profile: BasaltModelRegistry.Profile? = nil
    ) -> BasaltEngineSession.GenerationRequest {
        var turns: [BasaltEngineSession.Turn] = []
        if let system = decoded.system {
            let text = system.renderedText
            if !text.isEmpty { turns.append(.init(role: "system", content: text)) }
        }
        var images: [String] = []
        for msg in decoded.messages {
            turns.append(contentsOf: anthropicTurns(msg))
            images.append(contentsOf: msg.content.imageSources)
        }
        // A `tool_result` names only the call it answers; the template may want the tool's name too.
        let names = Dictionary(
            turns.flatMap(\.toolCalls).map { ($0.id, $0.function.name) }, uniquingKeysWith: { first, _ in first })
        for index in turns.indices where turns[index].role == "tool" && turns[index].name == nil {
            turns[index].name = turns[index].toolCallID.flatMap { names[$0] }
        }
        return makeGenerationRequest(
            .turns(turns), images: images, controls: GenerationControls(decoded),
            thinking: thinking(of: decoded.thinking), session: session, profile: profile)
    }

    private static func buildAnthropicResponse(
        _ result: BasaltEngineSession.GenerationResult,
        id: String,
        modelID: String
    ) -> AnthropicMessagesResponse {
        var blocks: [AnthropicContentBlockOut] = []
        if !result.reasoning.isEmpty {
            blocks.append(AnthropicContentBlockOut(type: "thinking", thinking: result.reasoning, signature: ""))
        }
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
        let index: Int
        let content_block: Block
        /// A `text` block opens with empty text, a `thinking` block with empty reasoning and signature.
        struct Block: Encodable, Sendable {
            let type: String
            let text: String?
            let thinking: String?
            let signature: String?
        }
    }

    private struct AnthropicBlockDelta: Encodable, Sendable {
        let type = "content_block_delta"
        let index: Int
        let delta: Delta
        /// `text_delta` carries `text`, `thinking_delta` carries `thinking`.
        struct Delta: Encodable, Sendable {
            let type: String
            let text: String?
            let thinking: String?
        }
    }

    private struct AnthropicBlockStop: Encodable, Sendable {
        let type = "content_block_stop"
        let index: Int
    }

    /// The content blocks of one streamed message: each opened when its first delta arrives, the
    /// previous one stopped first. Reasoning opens a `thinking` block; the answer a `text` block after it.
    private struct AnthropicBlockWriter {
        let writer: any ResponseBodyWriter
        private(set) var index = -1
        private(set) var open: String?

        init(writer: any ResponseBodyWriter) { self.writer = writer }

        mutating func write(_ text: String, as kind: String) async {
            guard !text.isEmpty else { return }
            await switchTo(kind)
            let delta =
                kind == "thinking"
                ? AnthropicBlockDelta.Delta(type: "thinking_delta", text: nil, thinking: text)
                : AnthropicBlockDelta.Delta(type: "text_delta", text: text, thinking: nil)
            if let bytes = try? AemiJSONBodyEncoder<AnthropicBlockDelta>()
                .encode(AnthropicBlockDelta(index: index, delta: delta))
            {
                try? await writer.write(sseFrame(bytes, event: "content_block_delta"))
            }
        }

        /// Stops the open block; a message that produced nothing still carries one empty text block.
        mutating func close() async {
            if open == nil { await switchTo("text") }
            await stop()
        }

        private mutating func switchTo(_ kind: String) async {
            guard open != kind else { return }
            await stop()
            index += 1
            open = kind
            let block =
                kind == "thinking"
                ? AnthropicBlockStart.Block(type: kind, text: nil, thinking: "", signature: "")
                : AnthropicBlockStart.Block(type: kind, text: "", thinking: nil, signature: nil)
            if let bytes = try? AemiJSONBodyEncoder<AnthropicBlockStart>()
                .encode(AnthropicBlockStart(index: index, content_block: block))
            {
                try? await writer.write(sseFrame(bytes, event: "content_block_start"))
            }
        }

        private mutating func stop() async {
            guard open != nil else { return }
            open = nil
            if let bytes = try? AemiJSONBodyEncoder<AnthropicBlockStop>().encode(AnthropicBlockStop(index: index)) {
                try? await writer.write(sseFrame(bytes, event: "content_block_stop"))
            }
        }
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
            var blocks = AnthropicBlockWriter(writer: writer)
            var outputTokens = 0
            var stopReason = "end_turn"
            for try await event in session.streamGenerate(request) {
                keepAlive.cancel()
                await blocks.write(event.reasoning, as: "thinking")
                await blocks.write(event.piece, as: "text")
                if event.isDone {
                    outputTokens = event.completionTokens
                    stopReason =
                        event.finishReason == "length"
                        ? "max_tokens"
                        : event.finishReason == "tool_calls" ? "tool_use" : "end_turn"
                }
            }
            await blocks.close()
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

extension BasaltHTTPRouter {
    /// One Anthropic message as the engine's turns: an assistant's `tool_use` blocks become its tool calls; a user's
    /// `tool_result` blocks become `tool` turns answering those calls, ahead of any text the message also carries.
    static func anthropicTurns(_ message: AnthropicMessageWire) -> [BasaltEngineSession.Turn] {
        guard case .blocks(let blocks) = message.content else {
            return [.init(role: message.role, content: message.content.renderedText)]
        }
        if message.role == "assistant" {
            let reasoning = message.content.renderedThinking
            return [
                .init(
                    role: "assistant", content: message.content.renderedText,
                    reasoning: reasoning.isEmpty ? nil : reasoning, toolCalls: blocks.compactMap(\.toolCall))
            ]
        }
        var turns: [BasaltEngineSession.Turn] = blocks.filter { $0.type == "tool_result" }
            .map { block in
                .init(role: "tool", content: block.content?.renderedText ?? "", toolCallID: block.tool_use_id)
            }
        let text = message.content.renderedText
        if !text.isEmpty || turns.isEmpty { turns.append(.init(role: message.role, content: text)) }
        return turns
    }
}
