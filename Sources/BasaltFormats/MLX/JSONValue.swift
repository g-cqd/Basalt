import Foundation
import BasaltCore

/// A JSON document as a closed enum, so nothing in this package ever holds an
/// `Any`.
///
/// Both JSON files the MLX loader reads are partly open-ended: `config.json`
/// carries per-architecture keys no shared model can enumerate, and a
/// safetensors header is a map from arbitrary tensor names to entries. The
/// obvious reach is `JSONSerialization` and `[String: Any]`, which then leaks a
/// dynamic cast into every read. This is the same flexibility with a type: it
/// decodes anything, and every access is a pattern match the compiler checks.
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
            // Integers before doubles: `vocab_size` decoded as a `Double` and
            // back is still exact at this scale, but a token id near 2^53 would
            // not be, and the round trip is avoidable.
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

    /// The value in the engine's format-neutral metadata vocabulary.
    ///
    /// - Returns: `nil` for JSON null, which carries no information a metadata
    ///   consumer could act on.
    /// - Complexity: O(*n*) in nodes beneath this one.
    var metadataValue: MetadataValue? {
        switch self {
        case .null: nil
        case .bool(let value): .boolean(value)
        case .integer(let value): .integer(Int64(value))
        case .number(let value): .float(value)
        case .string(let value): .string(value)
        case .array(let values): .array(values.compactMap(\.metadataValue))
        // Objects flatten to their sorted values: the metadata vocabulary is
        // flat by design, and a nested object's keys are recoverable from the
        // typed accessors that need them.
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
