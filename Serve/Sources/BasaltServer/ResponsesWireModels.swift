import BasaltEngine
import Foundation

/// Wire types for OpenAI's `POST /v1/responses` API (used by Codex and modern agent SDKs).
public struct OpenAIResponsesRequest: Decodable, Sendable {
    public let model: String?
    public let input: ResponsesInput
    public let instructions: String?
    public let max_output_tokens: Int?
    public let temperature: Float?
    public let top_p: Float?
    public let top_k: Int?
    public let min_p: Float?
    public let presence_penalty: Float?
    public let frequency_penalty: Float?
    public let repetition_penalty: Float?
    public let seed: UInt64?
    public let stop: StopParameter?
    public let tools: [ResponsesToolWire]?
    public let tool_choice: ResponsesToolChoiceWire?
    public let text: ResponsesTextConfig?
    public let reasoning: ResponsesReasoningConfig?
    /// Optional ID of an earlier `/v1/responses` turn to continue from server-side state.
    public let previous_response_id: String?
    /// Whether to persist this response for `previous_response_id` / `GET` lookup (default `true`).
    public let store: Bool?
    public let stream: Bool?
}

public enum ResponsesInput: Decodable, Sendable {
    case text(String)
    case items([ResponsesInputItem])

    public init(from decoder: any Decoder) throws {
        let single = try decoder.singleValueContainer()
        if let string = try? single.decode(String.self) {
            self = .text(string)
            return
        }
        self = .items(try single.decode([ResponsesInputItem].self))
    }
}

public struct ResponsesInputItem: Decodable, Sendable {
    public let type: String?
    public let role: String?
    public let content: ResponsesItemContent?
    public let call_id: String?
    public let name: String?
    public let arguments: String?
    public let output: String?
}

public enum ResponsesItemContent: Decodable, Sendable {
    case text(String)
    case parts([Part])

    public struct Part: Decodable, Sendable {
        public let type: String
        public let text: String?
        public let image_url: String?
    }

    public init(from decoder: any Decoder) throws {
        let single = try decoder.singleValueContainer()
        if let string = try? single.decode(String.self) {
            self = .text(string)
            return
        }
        self = .parts(try single.decode([Part].self))
    }

    var renderedText: String {
        switch self {
            case .text(let s): s
            case .parts(let parts): parts.compactMap(\.text).joined()
        }
    }

    var imageSources: [String] {
        guard case .parts(let parts) = self else { return [] }
        return parts.compactMap(\.image_url)
    }
}

/// Responses API function tool accepts either the flat shape (`{"type":"function","name":...,"parameters":...}`)
/// or Chat Completions' nested `function` object.
public struct ResponsesToolWire: Decodable, Sendable {
    public let type: String
    public let name: String?
    public let description: String?
    public let parameters: RawJSONValue?
    public let function: ToolDefinitionWire.FunctionSpec?

    var engineTool: ToolDefinitionWire? {
        guard type == "function" else { return nil }
        if let spec = function { return ToolDefinitionWire(type: "function", function: spec) }
        guard let name, !name.isEmpty else { return nil }
        return ToolDefinitionWire(
            type: "function",
            function: .init(name: name, description: description, parameters: parameters))
    }
}

/// Responses API `tool_choice`: `"auto"`, `"none"`, `"required"`, or `{"type":"function","name":"..."}` (also accepts
/// Chat Completions' nested `function.name`).
public enum ResponsesToolChoiceWire: Decodable, Sendable, Equatable {
    case auto
    case none
    case required
    case function(String)

    private struct Object: Decodable {
        struct Named: Decodable { let name: String }
        let type: String
        let name: String?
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
        let object = try single.decode(Object.self)
        guard object.type == "function", let name = object.name ?? object.function?.name, !name.isEmpty else {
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

public struct ResponsesTextConfig: Decodable, Sendable {
    public struct Format: Decodable, Sendable {
        public let type: String
        public let schema: RawJSONValue?
    }
    public let format: Format?

    var jsonSchema: String? {
        guard let format else { return nil }
        switch format.type {
            case "json_schema": return format.schema?.jsonString()
            case "json_object": return #"{"type":"object","additionalProperties":true}"#
            default: return nil
        }
    }
}

public struct ResponsesReasoningConfig: Decodable, Sendable {
    public let effort: String?

    var thinking: BasaltHTTPRouter.Thinking {
        switch effort?.lowercased() {
            case "none": (.disabled, nil)
            case "minimal": (.enabled, 128)
            case "low": (.enabled, 512)
            case "medium": (.enabled, 2048)
            case "high": (.enabled, nil)
            default: (.automatic, nil)
        }
    }
}

public struct OpenAIResponsesResponse: Encodable, Sendable {
    public let id: String
    public let object: String
    public let created_at: Int
    public let status: String
    public let model: String
    public let output: [ResponsesOutputItem]
    public let output_text: String
    public let usage: ResponsesUsage
}

public struct ResponsesOutputItem: Encodable, Sendable {
    public struct ContentPart: Encodable, Sendable {
        public let type: String
        public let text: String
    }

    public let id: String
    public let type: String
    public let status: String?
    public let role: String?
    public let content: [ContentPart]?
    public let summary: [ContentPart]?
    public let call_id: String?
    public let name: String?
    public let arguments: String?
}

public struct ResponsesUsage: Encodable, Sendable {
    public struct InputDetails: Encodable, Sendable {
        public let cached_tokens: Int
    }
    public struct OutputDetails: Encodable, Sendable {
        public let reasoning_tokens: Int
    }

    public let input_tokens: Int
    public let input_tokens_details: InputDetails
    public let output_tokens: Int
    public let output_tokens_details: OutputDetails
    public let total_tokens: Int
}
