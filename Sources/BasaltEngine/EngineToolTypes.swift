import AemiJSON

/// Wire-compatible tool invocation function name + serialized JSON arguments.
public struct ToolFunctionWire: Codable, Sendable, Equatable {
    public let name: String
    public let arguments: String

    public init(name: String, arguments: String) {
        self.name = name
        self.arguments = arguments
    }
}

/// Wire-compatible tool call emitted by the engine when tools are attached to a request.
public struct ToolCallWire: Codable, Sendable, Equatable {
    public let id: String
    public let type: String
    public let function: ToolFunctionWire

    public init(id: String, type: String = "function", function: ToolFunctionWire) {
        self.id = id
        self.type = type
        self.function = function
    }
}

/// Wire-compatible tool definition (OpenAI function-calling schema).
public struct ToolDefinitionWire: Codable, Sendable, Equatable {
    public let type: String
    public let function: FunctionSpec

    public struct FunctionSpec: Codable, Sendable, Equatable {
        public let name: String
        public let description: String?
        public let parameters: RawJSONValue?

        public init(name: String, description: String? = nil, parameters: RawJSONValue? = nil) {
            self.name = name
            self.description = description
            self.parameters = parameters
        }
    }

    public init(type: String = "function", function: FunctionSpec) {
        self.type = type
        self.function = function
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
