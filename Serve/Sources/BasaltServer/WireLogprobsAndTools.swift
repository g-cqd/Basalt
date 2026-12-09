import BasaltEngine

/// OpenAI chat's `logprobs` (also Ollama's `logprobs` array and Basalt's extension on Anthropic): one entry per
/// generated token.
public struct ChatLogprobs: Encodable, Sendable {
    public struct Token: Encodable, Sendable {
        public let token: String
        public let logprob: Float
        public let bytes: [UInt8]
        public let top_logprobs: [Alternative]

        init(_ entry: TokenLogprobEntry) {
            token = entry.text
            logprob = entry.logprob
            bytes = entry.bytes
            top_logprobs = entry.top.map { Alternative(token: $0.text, logprob: $0.logprob, bytes: $0.bytes) }
        }
    }

    public struct Alternative: Encodable, Sendable {
        public let token: String
        public let logprob: Float
        public let bytes: [UInt8]
    }

    public let content: [Token]

    init(_ entries: [TokenLogprobEntry]) {
        content = entries.map(Token.init)
    }

    static func tokens(_ entries: [TokenLogprobEntry]) -> [Token] {
        entries.map(Token.init)
    }
}

/// Legacy completions' `logprobs`: parallel arrays, the alternatives as text-to-log-probability maps, and each token's
/// character offset within the completion.
public struct TextLogprobs: Encodable, Sendable {
    public let tokens: [String]
    public let token_logprobs: [Float]
    public let top_logprobs: [[String: Float]]
    public let text_offset: [Int]

    init(_ entries: [TokenLogprobEntry], startingAt start: Int = 0) {
        tokens = entries.map(\.text)
        token_logprobs = entries.map(\.logprob)
        top_logprobs = entries.map { entry in
            Dictionary(entry.top.map { ($0.text, $0.logprob) }, uniquingKeysWith: { first, _ in first })
        }
        var offsets: [Int] = []
        var offset = start
        for entry in entries {
            offsets.append(offset)
            offset += entry.text.count
        }
        text_offset = offsets
    }
}

/// OpenAI's `tool_choice`: `"none"`, `"auto"`, `"required"`, or `{"type": "function", "function": {"name": "..."}}`.
public enum OpenAIToolChoiceWire: Decodable, Sendable, Equatable {
    case auto
    case none
    case required
    case function(String)

    private struct FunctionObject: Decodable {
        struct Named: Decodable { let name: String }
        let type: String
        let function: Named?
    }

    public init(from decoder: any Decoder) throws {
        let single = try decoder.singleValueContainer()
        if let string = try? single.decode(String.self) {
            switch string {
                case "none": self = .none
                case "auto": self = .auto
                case "required": self = .required
                default:
                    throw DecodingError.dataCorruptedError(
                        in: single, debugDescription: "Unsupported tool_choice '\(string)'")
            }
            return
        }
        let object = try single.decode(FunctionObject.self)
        guard object.type == "function", let name = object.function?.name, !name.isEmpty else {
            throw DecodingError.dataCorruptedError(
                in: single, debugDescription: "tool_choice object must name a function")
        }
        self = .function(name)
    }

    var engineChoice: BasaltEngineSession.ToolChoice {
        switch self {
            case .auto: .auto
            case .none: .none
            case .required: .required
            case .function(let name): .function(name)
        }
    }
}

/// Anthropic's `tool_choice`: `{"type": "auto" | "none" | "any"}` or `{"type": "tool", "name": "..."}`.
public struct AnthropicToolChoiceWire: Decodable, Sendable, Equatable {
    public let type: String
    public let name: String?

    var engineChoice: BasaltEngineSession.ToolChoice? {
        switch type {
            case "auto": .auto
            case "none": BasaltEngineSession.ToolChoice.none
            case "any": .required
            case "tool": name.flatMap { $0.isEmpty ? nil : .function($0) }
            default: nil
        }
    }
}
