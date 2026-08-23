/// One value from a model file's key-value header.
///
/// Widths are collapsed on purpose. GGUF distinguishes twelve numeric types and
/// safetensors' JSON header distinguishes none; a runtime that has to ask "is
/// this key a `uint32` or a `uint64`" before it can read `block_count` is
/// carrying the file format's problems into the transformer. What matters is
/// the value and whether it is signed, so that is what survives the boundary.
///
/// The accessors return optionals rather than throwing because a missing or
/// mistyped key is normal — architectures differ in which keys they set — and
/// ``ModelMetadata`` provides the throwing forms for keys that are genuinely
/// required.
public enum MetadataValue: Sendable, Hashable {
    case integer(Int64)
    case unsignedInteger(UInt64)
    case float(Double)
    case boolean(Bool)
    case string(String)
    case array([MetadataValue])

    /// The value as an `Int`, widening or narrowing where it fits exactly.
    ///
    /// A `UInt64` too large for `Int` returns `nil` rather than wrapping: the
    /// only way a header field is that large is corruption, and silently
    /// turning it negative would then be read as a valid layer count.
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

    /// The array as strings, or `nil` if any element is not one. Used for
    /// vocabularies and merge tables.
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

    /// The array as integers, or `nil` if any element is not one.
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

/// A model file's whole key-value header.
///
/// Kept alongside the parsed ``ArchitectureMetadata`` rather than discarded,
/// because the parsed form is necessarily a subset and the keys it drops —
/// chat templates, tokenizer tables, quantisation provenance, per-architecture
/// oddities — are needed by layers above this one. Throwing away the header
/// would make those layers reopen the file.
public struct ModelMetadata: Sendable, Hashable {
    public private(set) var values: [String: MetadataValue]

    /// Keys in the order the file listed them, which is the order a `gguf-dump`
    /// prints and therefore the order a bug report will quote.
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

    /// The value for `key`, or the value for the first alias that is present.
    ///
    /// Architectures spell the same concept differently — `llama.block_count`
    /// against `gemma3.block_count` — and MLX and GGUF disagree wholesale. One
    /// lookup that accepts alternatives keeps that mess out of the caller.
    public func first(of keys: [String]) -> MetadataValue? {
        for key in keys {
            if let value = values[key] { return value }
        }
        return nil
    }

    /// - Throws: ``EngineError/missingMetadata(key:)`` when no alias is present,
    ///   naming the first so the error says what to look for.
    public func requireInt(_ keys: [String]) throws(EngineError) -> Int {
        guard let value = first(of: keys) else {
            throw EngineError.missingMetadata(key: keys.first ?? "")
        }
        guard let integer = value.intValue else {
            throw EngineError.metadataTypeMismatch(key: keys.first ?? "", expected: "integer")
        }
        return integer
    }

    /// - Throws: ``EngineError/missingMetadata(key:)`` or
    ///   ``EngineError/metadataTypeMismatch(key:expected:)``.
    public func requireString(_ keys: [String]) throws(EngineError) -> String {
        guard let value = first(of: keys) else {
            throw EngineError.missingMetadata(key: keys.first ?? "")
        }
        guard let string = value.stringValue else {
            throw EngineError.metadataTypeMismatch(key: keys.first ?? "", expected: "string")
        }
        return string
    }

    /// The value for the first present alias, or `fallback`.
    public func float(_ keys: [String], default fallback: Float) -> Float {
        first(of: keys)?.floatValue ?? fallback
    }

    /// The value for the first present alias, or `fallback`.
    public func int(_ keys: [String], default fallback: Int) -> Int {
        first(of: keys)?.intValue ?? fallback
    }
}
