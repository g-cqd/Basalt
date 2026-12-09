import AemiJSON
import BasaltCore
import BasaltText
import Foundation

/// A request's prompt: the model's own chat template where it renders, the hand-written framing where not.
///
/// Through the template, tools reach the model in its own tool section and syntax, past tool calls and responses
/// are rendered as it was trained to read them, and `enable_thinking` is the template's variable. The framing
/// keeps the engine's JSON tool instructions and renders tool traffic as tagged text.
extension BasaltEngineSession {
    func buildPromptTokens(for request: GenerationRequest) -> [Int] {
        if let raw = request.rawPrompt { return rawPromptTokens(raw, for: request) }
        let tools = request.effectiveTools
        let templateTools = !tools.isEmpty && promptFormat.template?.readsTools == true
        var turns = request.turns
        var appendix: [String] = []
        if !tools.isEmpty, !templateTools { appendix.append(Self.renderToolPrompt(tools)) }
        if !tools.isEmpty {
            switch request.toolChoice {
                case .required:
                    appendix.append("You must call one of the available tools; do not reply without a tool call.")
                case .function(let name):
                    appendix.append("You must call the \"\(name)\" tool; do not reply without calling it.")
                case .auto, .none: break
            }
        }
        if let schema = request.jsonSchema, !schema.isEmpty {
            appendix.append("Respond ONLY with a single valid JSON document matching this JSON Schema:\n\(schema)")
        }
        if !appendix.isEmpty {
            let text = appendix.joined(separator: "\n\n")
            if let index = turns.firstIndex(where: { $0.role == "system" }) {
                turns[index].content += "\n\n" + text
            } else {
                turns.insert(Turn(role: "system", content: text), at: 0)
            }
        }
        if let ids = promptFormat.promptTokens(
            turns: turns.map(Self.chatTurn), tools: templateTools ? tools.map(\.templateValue) : [],
            thinking: templateThinking(request.thinking), continueFinalMessage: request.continueFinalMessage)
        {
            return ids
        }
        return tokenizer.formatChat(
            turns.map { Self.chatTurn($0).framed(reasoning: reasoningFormat) },
            continueFinalMessage: request.continueFinalMessage, reasoning: reasoningFormat,
            thinking: request.thinking != .disabled)
    }

    /// A raw prompt is the caller's text, encoded with the added tokens mapped. Only when the request sets thinking
    /// explicitly — a mode or a budget — does it get what the template would append after the assistant header
    /// (the opened block, or the empty one), on the understanding that a raw prompt ends at that header.
    func rawPromptTokens(_ raw: String, for request: GenerationRequest) -> [Int] {
        if let suffix = request.suffix, let fim = promptFormat.fim {
            return fim.encode(prefix: raw, suffix: suffix, tokenizer: tokenizer, spm: request.spmInfill)
        }
        var text = raw
        if let format = reasoningFormat, setsThinking(request) {
            text += format.generationPrompt(thinking: request.thinking != .disabled)
        }
        return tokenizer.encode(text, mappingAddedTokens: promptFormat.addedTokens)
    }

    /// Whether a raw-prompt request asked for thinking control, rather than leaving its prompt untouched.
    func setsThinking(_ request: GenerationRequest) -> Bool {
        request.thinking != .automatic || request.thinkingBudget != nil
    }

    /// `enable_thinking`: unset where the request leaves the template's default, or the model does not reason.
    func templateThinking(_ mode: ThinkingMode) -> Bool? {
        guard reasoningFormat != nil else { return nil }
        return switch mode {
            case .automatic: nil
            case .enabled: true
            case .disabled: false
        }
    }

    // MARK: - Turns

    /// A turn as the template reads it: arguments as an object, keys sorted so the prompt is stable.
    static func chatTurn(_ turn: Turn) -> ChatTurn {
        ChatTurn(
            role: turn.role, content: turn.content, reasoning: turn.reasoning,
            toolCalls: turn.toolCalls.map { call in
                ChatToolCall(
                    id: call.id, name: call.function.name,
                    arguments: TemplateValue(json: call.function.arguments) ?? .object([]))
            },
            toolCallID: turn.toolCallID, name: turn.name)
    }
}

extension ToolDefinitionWire {
    /// The tool as `tools[i]` in the OpenAI shape.
    var templateValue: TemplateValue {
        let spec = function
        var entries: [(key: String, value: TemplateValue)] = [("name", .string(spec.name))]
        if let description = spec.description { entries.append(("description", .string(description))) }
        if let parameters = spec.parameters { entries.append(("parameters", parameters.templateValue)) }
        return .object([("type", .string(type)), ("function", .object(entries))])
    }
}

extension RawJSONValue {
    /// The value for a template, object keys sorted: a dictionary's order is not stable, and the prompt must be.
    var templateValue: TemplateValue {
        switch self {
            case .null: .null
            case .bool(let value): .boolean(value)
            case .integer(let value): .integer(Int(value))
            case .number(let value): .number(value)
            case .string(let value): .string(value)
            case .array(let values): .array(values.map(\.templateValue))
            case .object(let entries):
                .object(entries.keys.sorted().map { key in (key, entries[key]?.templateValue ?? .null) })
        }
    }
}
