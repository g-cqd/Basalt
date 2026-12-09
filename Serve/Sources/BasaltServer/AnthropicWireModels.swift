public import BasaltEngine

// MARK: - Anthropic /v1/messages

public struct AnthropicMessageWire: Decodable, Sendable {
    public let role: String
    public let content: AnthropicContentInput
}

public enum AnthropicContentInput: Decodable, Sendable {
    case text(String)
    case blocks([AnthropicContentBlockInput])

    public var renderedText: String {
        switch self {
            case .text(let s): s
            case .blocks(let list): list.compactMap(\.text).joined(separator: "\n")
        }
    }

    /// The text of the turn's `thinking` blocks, as a client sends a past turn back.
    public var renderedThinking: String {
        switch self {
            case .text: ""
            case .blocks(let list): list.compactMap(\.thinking).joined(separator: "\n")
        }
    }

    public var imageSources: [String] {
        switch self {
            case .text: []
            case .blocks(let list): list.compactMap(\.imageSource)
        }
    }

    public init(from decoder: any Decoder) throws {
        let single = try decoder.singleValueContainer()
        if let s = try? single.decode(String.self) {
            self = .text(s)
        } else if let blocks = try? single.decode([AnthropicContentBlockInput].self) {
            self = .blocks(blocks)
        } else {
            throw DecodingError.typeMismatch(
                AnthropicContentInput.self,
                .init(codingPath: decoder.codingPath, debugDescription: "Expected String or content blocks"))
        }
    }
}

public struct AnthropicImageSourceInput: Decodable, Sendable {
    public let type: String?
    public let media_type: String?
    public let data: String?
    public let url: String?
}

public struct AnthropicContentBlockInput: Decodable, Sendable {
    public let type: String
    public let text: String?
    public let source: AnthropicImageSourceInput?
    /// A `thinking` block's reasoning.
    public let thinking: String?
    /// A `tool_use` block's call: its ID, the tool's name and the arguments object.
    public let id: String?
    public let name: String?
    public let input: RawJSONValue?
    /// A `tool_result` block's answer: the call it answers and what the tool returned (text, or text blocks).
    public let tool_use_id: String?
    public let content: AnthropicContentInput?

    /// The call a `tool_use` block made, as the engine's tool turns carry it.
    public var toolCall: ToolCallWire? {
        guard type == "tool_use", let id, let name else { return nil }
        return ToolCallWire(
            id: id, function: ToolFunctionWire(name: name, arguments: (input ?? .object([:])).jsonString()))
    }

    public var imageSource: String? {
        guard type == "image", let src = source else { return nil }
        if let url = src.url { return url }
        if let data = src.data {
            let media = src.media_type ?? "image/png"
            return "data:\(media);base64,\(data)"
        }
        return nil
    }
}

public struct AnthropicToolWire: Decodable, Sendable {
    public let name: String
    public let description: String?
    public let input_schema: RawJSONValue?
}

public struct AnthropicMessagesRequest: Decodable, Sendable {
    public let model: String?
    public let system: AnthropicContentInput?
    public let messages: [AnthropicMessageWire]
    public let max_tokens: Int
    public let temperature: Float?
    public let top_p: Float?
    public let top_k: Int?
    public let stop_sequences: [String]?
    public let tools: [AnthropicToolWire]?
    public let tool_choice: AnthropicToolChoiceWire?
    public let stream: Bool?
    /// Extended thinking: `{"type": "enabled", "budget_tokens": N}` or `{"type": "disabled"}`.
    public let thinking: AnthropicThinkingWire?
    /// Structured output: `{"type": "json_schema", "schema": {...}}`.
    public let output_format: AnthropicOutputFormatWire?
    // Basalt extensions, spelled as on OpenAI chat completions: the sampling controls Anthropic's API has no field for.
    public let min_p: Float?
    public let typical_p: Float?
    public let top_n_sigma: Float?
    public let presence_penalty: Float?
    public let frequency_penalty: Float?
    public let repetition_penalty: Float?
    public let dry_multiplier: Float?
    public let dry_base: Float?
    public let dry_allowed_length: Int?
    public let seed: UInt64?
    public let logit_bias: [String: Float]?
    public let logprobs: Bool?
    public let top_logprobs: Int?
    public let guided_regex: String?
    public let grammar: String?
}

public struct AnthropicOutputFormatWire: Decodable, Sendable {
    public let type: String
    public let schema: RawJSONValue?
}

public struct AnthropicThinkingWire: Decodable, Sendable {
    public let type: String
    public let budget_tokens: Int?
}

public struct AnthropicContentBlockOut: Encodable, Sendable {
    public let type: String
    public let text: String?
    public let id: String?
    public let name: String?
    public let input: RawJSONValue?
    /// A `thinking` block's reasoning, and its signature: empty, since a local model signs nothing.
    public let thinking: String?
    public let signature: String?

    public init(
        type: String, text: String? = nil, id: String? = nil, name: String? = nil, input: RawJSONValue? = nil,
        thinking: String? = nil, signature: String? = nil
    ) {
        (self.type, self.text, self.id, self.name, self.input) = (type, text, id, name, input)
        (self.thinking, self.signature) = (thinking, signature)
    }
}

public struct AnthropicUsageOut: Encodable, Sendable {
    public let input_tokens: Int
    public let output_tokens: Int
    public let cache_read_input_tokens: Int?
}

public struct AnthropicMessagesResponse: Encodable, Sendable {
    public let id: String
    public let type: String
    public let role: String
    public let model: String
    public let content: [AnthropicContentBlockOut]
    public let stop_reason: String
    public let usage: AnthropicUsageOut
    /// Basalt extension: each generated token's log-probability when the request asked (`logprobs: true`).
    public var logprobs: [ChatLogprobs.Token]?
}

/// `POST /v1/messages/count_tokens`: identical conversation fields to `/v1/messages` without requiring `max_tokens`.
public struct AnthropicCountTokensRequest: Decodable, Sendable {
    public let model: String?
    public let system: AnthropicContentInput?
    public let messages: [AnthropicMessageWire]
    public let tools: [AnthropicToolWire]?
    public let tool_choice: AnthropicToolChoiceWire?
    public let thinking: AnthropicThinkingWire?
}

public struct AnthropicCountTokensResponse: Encodable, Sendable {
    public let input_tokens: Int
}
