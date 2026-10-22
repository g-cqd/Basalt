/// One value from a model file's key-value header. Numeric widths are deliberately collapsed (GGUF has twelve, safetensors none) to just signed/unsigned/float.
public enum MetadataValue: Sendable, Hashable {
    case integer(Int64)
    case unsignedInteger(UInt64)
    case float(Double)
    case boolean(Bool)
    case string(String)
    case array([MetadataValue])

    /// A `UInt64` too large for `Int` returns `nil` rather than wrapping — wrapping would silently turn corruption into a valid-looking layer count.
    public var intValue: Int? {
        switch self {
            case .integer(let value): Int(exactly: value)
            case .unsignedInteger(let value): Int(exactly: value)
            case .float(let value): Int(exactly: value.rounded())
            case .boolean(let value): value ? 1 : 0
            case .string, .array: nil
        }
    }

    public var doubleValue: Double? {
        switch self {
            case .integer(let value): Double(value)
            case .unsignedInteger(let value): Double(value)
            case .float(let value): value
            case .boolean, .string, .array: nil
        }
    }

    public var floatValue: Float? { doubleValue.map(Float.init) }

    public var stringValue: String? {
        if case .string(let value) = self { value } else { nil }
    }

    public var boolValue: Bool? {
        switch self {
            case .boolean(let value): value
            case .integer(let value): value != 0
            case .unsignedInteger(let value): value != 0
            case .float, .string, .array: nil
        }
    }

    public var arrayValue: [MetadataValue]? {
        if case .array(let values) = self { values } else { nil }
    }

    public var stringArrayValue: [String]? {
        guard case .array(let values) = self else { return nil }
        var strings: [String] = []
        strings.reserveCapacity(values.count)
        for value in values {
            guard let string = value.stringValue else { return nil }
            strings.append(string)
        }
        return strings
    }

    public var intArrayValue: [Int]? {
        guard case .array(let values) = self else { return nil }
        var integers: [Int] = []
        integers.reserveCapacity(values.count)
        for value in values {
            guard let integer = value.intValue else { return nil }
            integers.append(integer)
        }
        return integers
    }
}

/// A model file's whole key-value header, kept alongside the parsed ``ArchitectureMetadata`` since the parsed form drops keys (chat templates, tokenizer tables, ...) that layers above still need.
public struct ModelMetadata: Sendable, Hashable {
    public private(set) var values: [String: MetadataValue]

    /// Keys in file order, matching what `gguf-dump` prints.
    public private(set) var keyOrder: [String]

    public init() {
        values = [:]
        keyOrder = []
    }

    public init(_ pairs: [(String, MetadataValue)]) {
        values = [:]
        keyOrder = []
        for (key, value) in pairs { self[key] = value }
    }

    public subscript(key: String) -> MetadataValue? {
        get { values[key] }
        set {
            if values[key] == nil, newValue != nil { keyOrder.append(key) }
            values[key] = newValue
        }
    }

    /// Accepts a list of aliases since architectures spell the same concept differently (`llama.block_count` vs `gemma3.block_count`) and MLX/GGUF disagree wholesale.
    public func first(of keys: [String]) -> MetadataValue? {
        for key in keys {
            if let value = values[key] { return value }
        }
        return nil
    }

    public func requireInt(_ keys: [String]) throws(EngineError) -> Int {
        guard let value = first(of: keys) else {
            throw EngineError.missingMetadata(key: keys.first ?? "")
        }
        guard let integer = value.intValue else {
            throw EngineError.metadataTypeMismatch(key: keys.first ?? "", expected: "integer")
        }
        return integer
    }

    public func requireString(_ keys: [String]) throws(EngineError) -> String {
        guard let value = first(of: keys) else {
            throw EngineError.missingMetadata(key: keys.first ?? "")
        }
        guard let string = value.stringValue else {
            throw EngineError.metadataTypeMismatch(key: keys.first ?? "", expected: "string")
        }
        return string
    }

    public func float(_ keys: [String], default fallback: Float) -> Float {
        first(of: keys)?.floatValue ?? fallback
    }

    public func int(_ keys: [String], default fallback: Int) -> Int {
        first(of: keys)?.intValue ?? fallback
    }
}
