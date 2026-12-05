import AemiJSON
import AemiJSONEngine
import BasaltCore

/// Uses `AemiJSONEngine.JSONValue` directly instead of maintaining a parallel JSON AST enum.
typealias JSONValue = AemiJSONEngine.JSONValue

extension AemiJSONEngine.JSONValue {
    var metadataValue: MetadataValue? {
        switch self {
            case .null: nil
            case .bool(let value): .boolean(value)
            case .int(let value): .integer(value)
            case .number(let value): .float(value)
            case .string(let value): .string(value)
            case .array(let values): .array(values.compactMap(\.metadataValue))
            case .object(let fields):
                .array(fields.keys.sorted().compactMap { fields[$0]?.metadataValue })
        }
    }

    var intValue: Int? {
        switch self {
            case .int(let value): Int(exactly: value)
            case .number(let value): Int(exactly: value.rounded())
            default: nil
        }
    }

    var stringValue: String? {
        if case .string(let value) = self { value } else { nil }
    }

    var arrayValue: [AemiJSONEngine.JSONValue]? {
        if case .array(let values) = self { values } else { nil }
    }

    var objectValue: [String: AemiJSONEngine.JSONValue]? {
        if case .object(let fields) = self {
            Dictionary(uniqueKeysWithValues: fields.map { ($0.key, $0.value) })
        } else {
            nil
        }
    }
}
