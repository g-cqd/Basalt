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
        if decoded.suffix != nil, !session.supportsFIM {
            return .problem(
                status: .badRequest,
                detail: "Model '\(session.modelName)' does not advertise fill-in-the-middle (FIM) tokens.")
        }
        // Only thinking the request sets: a profile does not turn a raw prompt into a templated one.
        let genReq = makeGenerationRequest(
            .raw(decoded.prompt), suffix: decoded.suffix, controls: GenerationControls(decoded),
            thinking: thinking(of: decoded), session: session, profile: profile)
        let count = choiceCount(for: decoded.n)
        let completionID = context.id.map { "cmpl-\($0)" } ?? "cmpl-basalt"
        let created = Int(Date().timeIntervalSince1970)
        let modelID = decoded.model ?? session.modelName

        if decoded.stream == true {
            return stampingSeed(
                genReq.seed,
                on: makeTextCompletionSSE(
                    session: session, request: genReq, count: count,
                    completionID: completionID, created: created, modelID: modelID))
        }

        do {
            let (choices, usage) = try await generateTextChoices(session: session, request: genReq, count: count)
            return stampingSeed(
                genReq.seed,
                on: encodeJSON(
                    TextCompletionResponse(
                        id: completionID, object: "text_completion", created: created,
                        model: modelID, choices: choices, usage: usage)))
        } catch {
            return inferenceProblem(for: error)
        }
    }

    private static func makeTextCompletionSSE(
        session: BasaltEngineSession,
        request: BasaltEngineSession.GenerationRequest,
        count: Int,
        completionID: String,
        created: Int,
        modelID: String
    ) -> ServerResponse {
        let chunkEncoder = AemiJSONBodyEncoder<TextCompletionResponse>()
        return .serverSentEvents { writer in
            let keepAlive = startSSEKeepAlive(writer: writer)
            defer { keepAlive.cancel() }
            for index in 0 ..< count {
                var offset = 0
                for try await event in session.streamGenerate(requestForChoice(request, index: index)) {
                    keepAlive.cancel()
                    if !event.logprobs.isEmpty {
                        var choice = TextCompletionChoice(index: index, text: "", finish_reason: nil)
                        choice.logprobs = TextLogprobs(event.logprobs, startingAt: offset)
                        offset += event.logprobs.reduce(0) { $0 + $1.text.count }
                        let chunk = TextCompletionResponse(
                            id: completionID, object: "text_completion", created: created,
                            model: modelID, choices: [choice], usage: nil)
                        if let payload = try? chunkEncoder.encode(chunk) { try? await writer.write(sseFrame(payload)) }
                    }
                    if !event.piece.isEmpty || !event.reasoning.isEmpty {
                        let choice = TextCompletionChoice(
                            index: index, text: event.piece, finish_reason: nil,
                            reasoning_content: event.reasoning.isEmpty ? nil : event.reasoning)
                        let chunk = TextCompletionResponse(
                            id: completionID, object: "text_completion", created: created,
                            model: modelID, choices: [choice], usage: nil)
                        if let payload = try? chunkEncoder.encode(chunk) { try? await writer.write(sseFrame(payload)) }
                    }
                    if event.isDone {
                        let done = TextCompletionResponse(
                            id: completionID, object: "text_completion", created: created, model: modelID,
                            choices: [.init(index: index, text: "", finish_reason: event.finishReason ?? "stop")],
                            usage: nil)
                        if let payload = try? chunkEncoder.encode(done) { try? await writer.write(sseFrame(payload)) }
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
        if let choice = decoded.tool_choice, choice.engineChoice == nil {
            return .problem(status: .badRequest, detail: "Invalid tool_choice type '\(choice.type)'.")
        }
        if let problem = GenerationControls(decoded).validateToolChoice() {
            return .problem(status: .badRequest, detail: problem)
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
                on: encodeJSON(
                    buildAnthropicResponse(
                        result, id: msgID, modelID: modelID, includeLogprobs: genReq.logprobs != nil)))
        } catch {
            return inferenceProblem(for: error)
        }
    }

    static func handleAnthropicCountTokens(
        request: HTTPRequest, body: RequestBody, registry: BasaltModelRegistry
    ) async -> ServerResponse {
        let decoded: AnthropicCountTokensRequest
        do {
            decoded = try await body.decode(
                using: AemiJSONBodyDecoder<AnthropicCountTokensRequest>(), for: request)
        } catch {
            return .problem(status: .badRequest, detail: "Invalid /v1/messages/count_tokens payload.")
        }
        let resolved: (session: BasaltEngineSession, profile: BasaltModelRegistry.Profile?)
        do {
            let hit = try await registry.session(for: decoded.model)
            resolved = (hit.session, hit.profile)
        } catch {
            return modelNotFoundProblem(for: decoded.model)
        }
        let turns = buildAnthropicTurns(system: decoded.system, messages: decoded.messages).turns
        let tools = (decoded.tools ?? [])
            .map { tool in
                ToolDefinitionWire(
                    type: "function",
                    function: .init(name: tool.name, description: tool.description, parameters: tool.input_schema))
            }
        let controls = GenerationControls(
            maxTokens: 1, tools: tools, toolChoice: decoded.tool_choice?.engineChoice ?? .auto)
        let genReq = makeGenerationRequest(
            .turns(turns), controls: controls, thinking: thinking(of: decoded.thinking),
            session: resolved.session, profile: resolved.profile)
        let tokens = await resolved.session.promptTokens(for: genReq)
        return encodeJSON(AnthropicCountTokensResponse(input_tokens: tokens.count))
    }

    private static func buildAnthropicTurns(
        system: AnthropicContentInput?, messages: [AnthropicMessageWire]
    ) -> (turns: [BasaltEngineSession.Turn], images: [String]) {
        var turns: [BasaltEngineSession.Turn] = []
        if let system {
            let text = system.renderedText
            if !text.isEmpty { turns.append(.init(role: "system", content: text)) }
        }
        var images: [String] = []
        for msg in messages {
            turns.append(contentsOf: anthropicTurns(msg))
            images.append(contentsOf: msg.content.imageSources)
        }
        let names = Dictionary(
            turns.flatMap(\.toolCalls).map { ($0.id, $0.function.name) }, uniquingKeysWith: { first, _ in first })
        for index in turns.indices where turns[index].role == "tool" && turns[index].name == nil {
            turns[index].name = turns[index].toolCallID.flatMap { names[$0] }
        }
        return (turns, images)
    }

    private static func buildAnthropicRequest(
        _ decoded: AnthropicMessagesRequest,
        session: BasaltEngineSession,
        profile: BasaltModelRegistry.Profile? = nil
    ) -> BasaltEngineSession.GenerationRequest {
        let (turns, images) = buildAnthropicTurns(system: decoded.system, messages: decoded.messages)
        return makeGenerationRequest(
            .turns(turns), images: images, controls: GenerationControls(decoded),
            thinking: thinking(of: decoded.thinking), session: session, profile: profile)
    }

    private static func buildAnthropicResponse(
        _ result: BasaltEngineSession.GenerationResult,
        id: String,
        modelID: String,
        includeLogprobs: Bool = false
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
                    ? result.cachedPromptTokens : nil),
            logprobs: includeLogprobs ? ChatLogprobs.tokens(result.logprobs) : nil)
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
        /// A `text` block opens with empty text, a `thinking` block with empty reasoning and signature, a `tool_use`
        /// block with its `id`, `name` and empty `input` object.
        struct Block: Encodable, Sendable {
            let type: String
            let text: String?
            let thinking: String?
            let signature: String?
            let id: String?
            let name: String?
            let input: RawJSONValue?

            init(
                type: String, text: String? = nil, thinking: String? = nil, signature: String? = nil,
                id: String? = nil, name: String? = nil, input: RawJSONValue? = nil
            ) {
                (self.type, self.text, self.thinking, self.signature) = (type, text, thinking, signature)
                (self.id, self.name, self.input) = (id, name, input)
            }
        }
    }

    private struct AnthropicBlockDelta: Encodable, Sendable {
        let type = "content_block_delta"
        let index: Int
        let delta: Delta
        /// `text_delta` carries `text`, `thinking_delta` carries `thinking`, `input_json_delta` carries `partial_json`.
        struct Delta: Encodable, Sendable {
            let type: String
            let text: String?
            let thinking: String?
            let partial_json: String?

            init(type: String, text: String? = nil, thinking: String? = nil, partial_json: String? = nil) {
                (self.type, self.text, self.thinking, self.partial_json) = (type, text, thinking, partial_json)
            }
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
        private(set) var emittedAny = false

        init(writer: any ResponseBodyWriter) { self.writer = writer }

        mutating func write(_ text: String, as kind: String) async {
            guard !text.isEmpty else { return }
            await switchTo(kind)
            let delta =
                kind == "thinking"
                ? AnthropicBlockDelta.Delta(type: "thinking_delta", thinking: text)
                : AnthropicBlockDelta.Delta(type: "text_delta", text: text)
            if let bytes = try? AemiJSONBodyEncoder<AnthropicBlockDelta>()
                .encode(AnthropicBlockDelta(index: index, delta: delta))
            {
                try? await writer.write(sseFrame(bytes, event: "content_block_delta"))
            }
        }

        /// Emits a complete `tool_use` content block (start, `input_json_delta`, stop).
        mutating func writeToolCall(_ call: ToolCallWire) async {
            await stop()
            index += 1
            emittedAny = true
            let start = AnthropicBlockStart(
                index: index,
                content_block: .init(type: "tool_use", id: call.id, name: call.function.name, input: .object([:])))
            if let bytes = try? AemiJSONBodyEncoder<AnthropicBlockStart>().encode(start) {
                try? await writer.write(sseFrame(bytes, event: "content_block_start"))
            }
            let delta = AnthropicBlockDelta(
                index: index, delta: .init(type: "input_json_delta", partial_json: call.function.arguments))
            if let bytes = try? AemiJSONBodyEncoder<AnthropicBlockDelta>().encode(delta) {
                try? await writer.write(sseFrame(bytes, event: "content_block_delta"))
            }
            if let bytes = try? AemiJSONBodyEncoder<AnthropicBlockStop>().encode(AnthropicBlockStop(index: index)) {
                try? await writer.write(sseFrame(bytes, event: "content_block_stop"))
            }
        }

        /// Stops the open block; a message that produced nothing still carries one empty text block.
        mutating func close() async {
            if !emittedAny { await switchTo("text") }
            await stop()
        }

        private mutating func switchTo(_ kind: String) async {
            guard open != kind else { return }
            await stop()
            index += 1
            open = kind
            emittedAny = true
            let block =
                kind == "thinking"
                ? AnthropicBlockStart.Block(type: kind, thinking: "", signature: "")
                : AnthropicBlockStart.Block(type: kind, text: "")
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
                    for call in event.toolCalls { await blocks.writeToolCall(call) }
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
