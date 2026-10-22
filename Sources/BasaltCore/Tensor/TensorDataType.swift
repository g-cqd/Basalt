/// The element type of an *unquantised* tensor, or the type a quantised tensor is dequantised into. A backend that supports fp16 and one that only supports fp32 are not interchangeable, so the dispatcher must see the difference.
public enum TensorDataType: String, Sendable, Hashable, Codable, CaseIterable {
    case float32 = "f32"
    case float16 = "f16"
    case bfloat16 = "bf16"
    case int32 = "i32"
    case int8 = "i8"
    case uint8 = "u8"

    public var byteWidth: Int {
        switch self {
            case .float32, .int32: 4
            case .float16, .bfloat16: 2
            case .int8, .uint8: 1
        }
    }

    public var isFloatingPoint: Bool {
        switch self {
            case .float32, .float16, .bfloat16: true
            case .int32, .int8, .uint8: false
        }
    }

    /// Deliberately `Int` throughout: a 128k-vocab embedding at 4096 wide in fp16 is already 1 GiB, so intermediate arithmetic in a narrower type would overflow within range the engine must handle.
    public func byteCount(forElements count: Int) -> Int {
        count * byteWidth
    }
}

extension TensorDataType: CodingKeyRepresentable {
    /// Lets a calibration file key its per-precision rates by name (`"f16": 3046.0`) instead of the array-of-pairs Swift would otherwise emit for a non-string dictionary key.
    public var codingKey: any CodingKey { StringCodingKey(rawValue) }

    public init?<K: CodingKey>(codingKey: K) {
        self.init(rawValue: codingKey.stringValue)
    }
}

private struct StringCodingKey: CodingKey {
    let stringValue: String
    var intValue: Int? { nil }
    init(_ stringValue: String) { self.stringValue = stringValue }
    init?(stringValue: String) { self.stringValue = stringValue }
    init?(intValue: Int) { nil }
}
