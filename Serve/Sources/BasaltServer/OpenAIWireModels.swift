import AemiJSON
import Foundation
public import HTTPServer

/// Aliases to `AemiHTTP`'s native zero-Foundation `AemiJSONBodyDecoder` / `AemiJSONBodyEncoder`.
public typealias AemiJSONDecoder<Value: Decodable & Sendable> = AemiJSONBodyDecoder<Value>
public typealias AemiJSONEncoder<Value: Encodable & Sendable> = AemiJSONBodyEncoder<Value>

// MARK: - OpenAI Chat Completions (Text + Multimodal Vision)

public struct ImageURLWire: Codable, Sendable {
    public let url: String
    public let detail: String?

    public init(url: String, detail: String? = nil) {
        self.url = url
        self.detail = detail
    }
}

public struct ChatContentPartWire: Codable, Sendable {
    public let type: String
    public let text: String?
    public let image_url: ImageURLWire?

    public init(type: String, text: String? = nil, image_url: ImageURLWire? = nil) {
        self.type = type
        self.text = text
        self.image_url = image_url
    }
}

public enum ChatMessageContent: Codable, Sendable {
    case text(String)
    case parts([ChatContentPartWire])

    public var renderedText: String {
        switch self {
            case .text(let s): s
            case .parts(let parts):
                parts.compactMap { $0.type == "text" ? $0.text : nil }.joined(separator: "\n")
        }
    }

    public var imageSources: [String] {
        switch self {
            case .text: []
            case .parts(let parts):
                parts.compactMap { $0.type == "image_url" ? $0.image_url?.url : nil }
        }
    }

    public init(from decoder: any Decoder) throws {
        let single = try decoder.singleValueContainer()
        if let s = try? single.decode(String.self) {
            self = .text(s)
        } else if let parts = try? single.decode([ChatContentPartWire].self) {
            self = .parts(parts)
        } else {
            throw DecodingError.typeMismatch(
                ChatMessageContent.self,
                .init(codingPath: decoder.codingPath, debugDescription: "Expected String or content parts"))
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var single = encoder.singleValueContainer()
        switch self {
            case .text(let s): try single.encode(s)
            case .parts(let parts): try single.encode(parts)
        }
    }
}

public struct ChatMessage: Codable, Sendable {
    public let role: String
    public let content: String?
    public let contentParts: [ChatContentPartWire]?
    public let images: [String]?
    public let name: String?
    public let tool_call_id: String?
    public let tool_calls: [ToolCallWire]?

    private enum CodingKeys: String, CodingKey {
        case role, content, images, name, tool_call_id, tool_calls
    }

    public init(
        role: String,
        content: String? = nil,
        images: [String]? = nil,
        name: String? = nil,
        tool_call_id: String? = nil,
        tool_calls: [ToolCallWire]? = nil
    ) {
        self.role = role
        self.content = content
        self.contentParts = nil
        self.images = images
        self.name = name
        self.tool_call_id = tool_call_id
        self.tool_calls = tool_calls
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.role = try c.decode(String.self, forKey: .role)
        self.images = try c.decodeIfPresent([String].self, forKey: .images)
        self.name = try c.decodeIfPresent(String.self, forKey: .name)
        self.tool_call_id = try c.decodeIfPresent(String.self, forKey: .tool_call_id)
        self.tool_calls = try c.decodeIfPresent([ToolCallWire].self, forKey: .tool_calls)
        if let raw = try c.decodeIfPresent(ChatMessageContent.self, forKey: .content) {
            switch raw {
                case .text(let s):
                    self.content = s
                    self.contentParts = nil
                case .parts(let parts):
                    self.content = raw.renderedText
                    self.contentParts = parts
            }
        } else {
            self.content = nil
            self.contentParts = nil
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(role, forKey: .role)
        try c.encodeIfPresent(content, forKey: .content)
        try c.encodeIfPresent(name, forKey: .name)
        try c.encodeIfPresent(tool_call_id, forKey: .tool_call_id)
        try c.encodeIfPresent(tool_calls, forKey: .tool_calls)
    }

    public var allImageSources: [String] {
        var out = images ?? []
        if let parts = contentParts {
            for p in parts where p.type == "image_url" {
                if let u = p.image_url?.url { out.append(u) }
            }
        }
        return out
    }
}

public struct ToolFunctionWire: Codable, Sendable {
    public let name: String
    public let arguments: String

    public init(name: String, arguments: String) {
        self.name = name
        self.arguments = arguments
    }
}

public struct ToolCallWire: Codable, Sendable {
    public let id: String
    public let type: String
    public let function: ToolFunctionWire

    public init(id: String, type: String = "function", function: ToolFunctionWire) {
        self.id = id
        self.type = type
        self.function = function
    }
}

public struct ToolDefinitionWire: Codable, Sendable {
    public let type: String
    public let function: FunctionSpec

    public struct FunctionSpec: Codable, Sendable {
        public let name: String
        public let description: String?
        public let parameters: RawJSONValue?
    }
}

/// Arbitrary JSON value preserved verbatim so JSON Schema definitions inside `response_format`
/// and `tools[].function.parameters` round-trip cleanly into `JSONGrammar` and tool prompts.
public enum RawJSONValue: Codable, Sendable, Equatable {
    case null
    case bool(Bool)
    case integer(Int64)
    case number(Double)
    case string(String)
    case array([RawJSONValue])
    case object([String: RawJSONValue])

    public init(from decoder: any Decoder) throws {
        let single = try decoder.singleValueContainer()
        if single.decodeNil() {
            self = .null
        } else if let b = try? single.decode(Bool.self) {
            self = .bool(b)
        } else if let i = try? single.decode(Int64.self) {
            self = .integer(i)
        } else if let d = try? single.decode(Double.self) {
            self = .number(d)
        } else if let s = try? single.decode(String.self) {
            self = .string(s)
        } else if let a = try? single.decode([RawJSONValue].self) {
            self = .array(a)
        } else if let o = try? single.decode([String: RawJSONValue].self) {
            self = .object(o)
        } else {
            throw DecodingError.dataCorruptedError(
                in: single, debugDescription: "Unsupported JSON value")
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var single = encoder.singleValueContainer()
        switch self {
            case .null: try single.encodeNil()
            case .bool(let b): try single.encode(b)
            case .integer(let i): try single.encode(i)
            case .number(let d): try single.encode(d)
            case .string(let s): try single.encode(s)
            case .array(let a): try single.encode(a)
            case .object(let o): try single.encode(o)
        }
    }

    public func jsonString() -> String {
        guard let bytes = try? AemiJSON.JSONEncoder().encodeToBytes(self) else { return "{}" }
        return String(decoding: bytes, as: UTF8.self)
    }
}

public struct ResponseFormatWire: Codable, Sendable {
    public let type: String
    public let json_schema: JSONSchemaSpec?

    public struct JSONSchemaSpec: Codable, Sendable {
        public let name: String?
        public let schema: RawJSONValue?
    }
}

/// Decodes OpenAI's `stop` field which may be either a single string or an array of strings.
public enum StopParameter: Codable, Sendable {
    case single(String)
    case list([String])

    public var strings: [String] {
        switch self {
            case .single(let s): s.isEmpty ? [] : [s]
            case .list(let a): a.filter { !$0.isEmpty }
        }
    }

    public init(from decoder: any Decoder) throws {
        let single = try decoder.singleValueContainer()
        if let s = try? single.decode(String.self) {
            self = .single(s)
        } else if let list = try? single.decode([String].self) {
            self = .list(list)
        } else {
            throw DecodingError.typeMismatch(
                StopParameter.self,
                .init(codingPath: decoder.codingPath, debugDescription: "Expected String or [String]"))
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var single = encoder.singleValueContainer()
        switch self {
            case .single(let s): try single.encode(s)
            case .list(let a): try single.encode(a)
        }
    }
}

public struct StreamOptionsWire: Codable, Sendable {
    public let include_usage: Bool?
}

public struct ChatCompletionRequest: Decodable, Sendable {
    public let model: String?
    public let messages: [ChatMessage]
    public let max_tokens: Int?
    public let max_completion_tokens: Int?
    public let temperature: Float?
    public let top_p: Float?
    public let top_k: Int?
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
    public let stop: StopParameter?
    public let logit_bias: [String: Float]?
    public let response_format: ResponseFormatWire?
    public let tools: [ToolDefinitionWire]?
    public let stream: Bool?
    public let stream_options: StreamOptionsWire?
}

public struct UsageStats: Encodable, Sendable {
    public let prompt_tokens: Int
    public let completion_tokens: Int
    public let total_tokens: Int
    public let cached_prefix_tokens: Int

    public init(
        prompt_tokens: Int, completion_tokens: Int, total_tokens: Int,
        cached_prefix_tokens: Int = 0
    ) {
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens
        self.cached_prefix_tokens = cached_prefix_tokens
    }
}

public struct ChatCompletionChoice: Encodable, Sendable {
    public let index: Int
    public let message: ChatMessage
    public let finish_reason: String
}

public struct ChatCompletionResponse: Encodable, Sendable {
    public let id: String
    public let object: String
    public let created: Int
    public let model: String
    public let system_fingerprint: String?
    public let choices: [ChatCompletionChoice]
    public let usage: UsageStats

    public init(
        id: String, object: String, created: Int, model: String,
        system_fingerprint: String? = nil, choices: [ChatCompletionChoice], usage: UsageStats
    ) {
        (self.id, self.object, self.created, self.model) = (id, object, created, model)
        (self.system_fingerprint, self.choices, self.usage) = (system_fingerprint, choices, usage)
    }
}

public struct ChatDelta: Encodable, Sendable {
    public let role: String?
    public let content: String?
    public let tool_calls: [ToolCallWire]?
}

public struct ChatStreamChoice: Encodable, Sendable {
    public let index: Int
    public let delta: ChatDelta
    public let finish_reason: String?
}

public struct ChatStreamChunk: Encodable, Sendable {
    public let id: String
    public let object: String
    public let created: Int
    public let model: String
    public let system_fingerprint: String?
    public let choices: [ChatStreamChoice]
    public let usage: UsageStats?

    public init(
        id: String, object: String, created: Int, model: String,
        system_fingerprint: String? = nil, choices: [ChatStreamChoice], usage: UsageStats?
    ) {
        (self.id, self.object, self.created, self.model) = (id, object, created, model)
        (self.system_fingerprint, self.choices, self.usage) = (system_fingerprint, choices, usage)
    }
}

// MARK: - OpenAI Legacy /v1/completions

public struct TextCompletionRequest: Decodable, Sendable {
    public let model: String?
    public let prompt: String
    public let max_tokens: Int?
    public let temperature: Float?
    public let top_p: Float?
    public let top_k: Int?
    public let min_p: Float?
    public let presence_penalty: Float?
    public let frequency_penalty: Float?
    public let repetition_penalty: Float?
    public let seed: UInt64?
    public let stop: StopParameter?
    public let logit_bias: [String: Float]?
    public let stream: Bool?
}

public struct TextCompletionChoice: Encodable, Sendable {
    public let index: Int
    public let text: String
    public let finish_reason: String?
}

public struct TextCompletionResponse: Encodable, Sendable {
    public let id: String
    public let object: String
    public let created: Int
    public let model: String
    public let choices: [TextCompletionChoice]
    public let usage: UsageStats?
}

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
    public let stream: Bool?
}

public struct AnthropicContentBlockOut: Encodable, Sendable {
    public let type: String
    public let text: String?
    public let id: String?
    public let name: String?
    public let input: RawJSONValue?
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
}

// MARK: - Embeddings, Models, Health, Tokenize/Detokenize

public struct EmbeddingRequest: Decodable, Sendable {
    public let model: String?
    public let input: String
}

public struct EmbeddingData: Encodable, Sendable {
    public let object: String
    public let index: Int
    public let embedding: [Float]
}

public struct EmbeddingResponse: Encodable, Sendable {
    public let object: String
    public let data: [EmbeddingData]
    public let model: String
    public let usage: UsageStats
}

public struct ModelCard: Encodable, Sendable {
    public let id: String
    public let object: String
    public let owned_by: String
    public let architecture: String
    public let layers: Int
    public let embedding_dimension: Int
    public let vocabulary_size: Int
    public let accelerator: String
    public let backends: String
}

public struct ModelListResponse: Encodable, Sendable {
    public let object: String
    public let data: [ModelCard]
}

public struct HealthResponse: Encodable, Sendable {
    public let status: String
    public let model: String
    public let accelerator: String
    public let backend: String
}

public struct TokenizeRequest: Decodable, Sendable {
    public let content: String
}

public struct TokenizeResponse: Encodable, Sendable {
    public let tokens: [Int]
}

public struct DetokenizeRequest: Decodable, Sendable {
    public let tokens: [Int]
}

public struct DetokenizeResponse: Encodable, Sendable {
    public let content: String
}
