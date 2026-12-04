import AemiJSON
import Foundation
public import HTTPCore

/// Typed JSON `BodyDecoder` / `BodyEncoder` adapters plugging `AemiJSON` directly into
/// `AemiHTTP`'s `RequestBody.decode(using:for:)` and `ServerResponse.encoded(_:using:status:)`.
public struct AemiJSONDecoder<Value: Decodable & Sendable>: BodyDecoder {
    public init(_: Value.Type = Value.self) {}

    public func decode(_ body: [UInt8], contentType: String?) throws -> Value {
        let decoder = AemiJSON.JSONDecoder()
        return try decoder.decode(Value.self, from: body)
    }
}

public struct AemiJSONEncoder<Value: Encodable & Sendable>: BodyEncoder {
    public var contentType: String { "application/json" }

    public init(_: Value.Type = Value.self) {}

    public func encode(_ value: Value) throws -> [UInt8] {
        let encoder = AemiJSON.JSONEncoder()
        return try encoder.encodeToBytes(value)
    }
}

// MARK: - OpenAI-compatible wire models (Codable via AemiJSON, zero hand-rolled JSON escaping)

public struct HealthResponse: Encodable, Sendable {
    public let status: String
    public let model: String
    public let backend: String
}

public struct ModelListResponse: Encodable, Sendable {
    public struct Entry: Encodable, Sendable {
        public let id: String
        public let object: String
        public let owned_by: String
    }

    public let object: String
    public let data: [Entry]
}

public struct ChatCompletionsRequest: Decodable, Sendable {
    public struct Message: Decodable, Sendable {
        public let role: String
        public let content: String
    }

    public let model: String?
    public let messages: [Message]
    public let max_tokens: Int?
    public let temperature: Float?
    public let stream: Bool?
}

public struct ChatCompletionResponse: Encodable, Sendable {
    public struct Choice: Encodable, Sendable {
        public struct Message: Encodable, Sendable {
            public let role: String
            public let content: String
        }

        public let index: Int
        public let message: Message
        public let finish_reason: String
    }

    public struct Usage: Encodable, Sendable {
        public let prompt_tokens: Int
        public let completion_tokens: Int
        public let total_tokens: Int
        public let cached_prefix_tokens: Int
    }

    public let id: String
    public let object: String
    public let model: String
    public let choices: [Choice]
    public let usage: Usage
}

public struct ChatCompletionChunk: Encodable, Sendable {
    public struct Choice: Encodable, Sendable {
        public struct Delta: Encodable, Sendable {
            public let content: String?
        }

        public let index: Int
        public let delta: Delta
        public let finish_reason: String?
    }

    public let id: String
    public let object: String
    public let model: String
    public let choices: [Choice]
}

public struct EmbeddingsRequest: Decodable, Sendable {
    public let input: String
    public let model: String?
}

public struct EmbeddingsResponse: Encodable, Sendable {
    public struct Item: Encodable, Sendable {
        public let object: String
        public let index: Int
        public let embedding: [Float]
    }

    public struct Usage: Encodable, Sendable {
        public let prompt_tokens: Int
        public let total_tokens: Int
    }

    public let object: String
    public let data: [Item]
    public let model: String
    public let usage: Usage
}
