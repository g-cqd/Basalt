import BasaltCore
import Foundation

enum JSONValue: Decodable, Sendable, Hashable {
    case null
    case bool(Bool)
    case number(Double)
    case integer(Int)
    case string(String)
    case array([JSONValue])
    case object([String: JSONValue])

    init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let value = try? container.decode(Bool.self) {
            self = .bool(value)
        } else if let value = try? container.decode(Int.self) {
            // Integers tried before doubles: exact at typical scale, but a token id near 2^53 would lose precision through Double — order avoids the round trip.
            self = .integer(value)
        } else if let value = try? container.decode(Double.self) {
            self = .number(value)
        } else if let value = try? container.decode(String.self) {
            self = .string(value)
        } else if let value = try? container.decode([JSONValue].self) {
            self = .array(value)
        } else {
            self = .object(try container.decode([String: JSONValue].self))
        }
    }

    var metadataValue: MetadataValue? {
        switch self {
            case .null: nil
            case .bool(let value): .boolean(value)
            case .integer(let value): .integer(Int64(value))
            case .number(let value): .float(value)
            case .string(let value): .string(value)
            case .array(let values): .array(values.compactMap(\.metadataValue))
            case .object(let fields):
                .array(fields.keys.sorted().compactMap { fields[$0]?.metadataValue })
        }
    }

    var intValue: Int? {
        switch self {
            case .integer(let value): value
            case .number(let value): Int(exactly: value.rounded())
            default: nil
        }
    }

    var stringValue: String? {
        if case .string(let value) = self { value } else { nil }
    }

    var arrayValue: [JSONValue]? {
        if case .array(let values) = self { values } else { nil }
    }

    var objectValue: [String: JSONValue]? {
        if case .object(let fields) = self { fields } else { nil }
    }
}
