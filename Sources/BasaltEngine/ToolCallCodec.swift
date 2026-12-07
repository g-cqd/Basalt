import BasaltText
import Foundation

/// The engine's side of ``ToolCallSyntax``: wire types in and out, parameter types from the request's tools.
enum ToolCallCodec {
    static func calls(in text: String, tools: [ToolDefinitionWire]) -> [ToolCallWire] {
        ToolCallSyntax.calls(in: text) { tool, parameter in
            type(of: parameter, in: tools.first { $0.function.name == tool }?.function.parameters)
        }
        .enumerated()
        .map { index, call in
            ToolCallWire(
                id: "call_\(index)_\(UUID().uuidString.prefix(8))", type: "function",
                function: ToolFunctionWire(name: call.name, arguments: call.arguments))
        }
    }

    static func strip(_ text: String) -> String { ToolCallSyntax.strip(text) }

    /// The schema type of `key`, the first non-`null` one where several are allowed.
    static func type(of key: String, in schema: RawJSONValue?) -> String? {
        guard case .object(let root)? = schema, case .object(let properties)? = root["properties"],
            case .object(let property)? = properties[key]
        else { return nil }
        switch property["type"] {
            case .string(let type)?: return type
            case .array(let types)?:
                return types.lazy.compactMap { if case .string(let type) = $0, type != "null" { type } else { nil } }
                    .first
            default: return nil
        }
    }
}
