import Jinja

/// JSON-shaped data handed to a chat template: messages, tools, and variables such as `enable_thinking`.
///
/// Objects keep their keys in the order given, because templates print them — a tool's schema reaches the
/// model through `tojson` — and a prompt that changed with the order of a dictionary would miss the prefix
/// cache on every request. Callers holding unordered dictionaries sort the keys first.
public indirect enum TemplateValue: Sendable {
    case null
    case boolean(Bool)
    case integer(Int)
    case number(Double)
    case string(String)
    case array([TemplateValue])
    case object([(key: String, value: TemplateValue)])

    var jinja: Value {
        switch self {
            case .null: .null
            case .boolean(let value): .boolean(value)
            case .integer(let value): .int(value)
            case .number(let value): .double(value)
            case .string(let value): .string(value)
            case .array(let values): .array(values.map(\.jinja))
            case .object(let entries):
                .object(
                    OrderedDictionary(
                        entries.map { (ObjectKey.string($0.key), $0.value.jinja) }, uniquingKeysWith: { $1 }))
        }
    }
}

/// A conversation turn as a chat template reads it: what `transformers` passes as one element of `messages`.
public struct ChatTurn: Sendable {
    public var role: String
    public var content: String
    /// The reasoning an assistant turn wrote before `content`, rendered where the template puts past reasoning.
    public var reasoning: String?
    public var toolCalls: [ChatToolCall]
    /// On a `tool` turn: the call it answers, and the tool's name.
    public var toolCallID: String?
    public var name: String?

    public init(
        role: String, content: String, reasoning: String? = nil, toolCalls: [ChatToolCall] = [],
        toolCallID: String? = nil, name: String? = nil
    ) {
        self.role = role
        self.content = content
        self.reasoning = reasoning
        self.toolCalls = toolCalls
        self.toolCallID = toolCallID
        self.name = name
    }

    /// The turn as `messages[i]`: `tool_calls` in the OpenAI shape, arguments as an object.
    var templateValue: TemplateValue {
        var entries: [(key: String, value: TemplateValue)] = [
            ("role", .string(role)), ("content", .string(content))
        ]
        if let reasoning, !reasoning.isEmpty { entries.append(("reasoning_content", .string(reasoning))) }
        if !toolCalls.isEmpty {
            entries.append(("tool_calls", .array(toolCalls.map(\.templateValue))))
        }
        if let toolCallID { entries.append(("tool_call_id", .string(toolCallID))) }
        if let name { entries.append(("name", .string(name))) }
        return .object(entries)
    }
}

/// A call an assistant turn made.
public struct ChatToolCall: Sendable {
    public var id: String?
    public var name: String
    /// The arguments as an object, which templates iterate (`for name in tool_call.arguments`).
    public var arguments: TemplateValue

    public init(id: String? = nil, name: String, arguments: TemplateValue) {
        self.id = id
        self.name = name
        self.arguments = arguments
    }

    var templateValue: TemplateValue {
        let function: [(key: String, value: TemplateValue)] = [("name", .string(name)), ("arguments", arguments)]
        var entries: [(key: String, value: TemplateValue)] = [
            ("type", .string("function")), ("function", .object(function))
        ]
        if let id { entries.insert(("id", .string(id)), at: 0) }
        return .object(entries)
    }
}
