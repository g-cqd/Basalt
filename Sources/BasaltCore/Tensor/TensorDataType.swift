/// The element type of an *unquantised* tensor, or the type a quantised tensor
/// is dequantised into.
///
/// The raw values are the short spellings a calibration file and a format
/// loader both use, so a measured number can be attributed to a precision
/// without a lookup table living in three places.
///
/// Precision is not a cosmetic choice on this hardware. The same GEMM measured
/// 3046 GFLOP/s in fp16 through raw AMX against 1283 through the best public
/// fp16 path, and the GPU's fp16 `simdgroup_matrix` path is roughly 5x its
/// register-tiled fp32 one — so a backend that supports fp16 and a backend that
/// only supports fp32 are not interchangeable, and the dispatcher has to see
/// the difference.
public enum TensorDataType: String, Sendable, Hashable, Codable, CaseIterable {
    case float32 = "f32"
    case float16 = "f16"
    case bfloat16 = "bf16"
    case int32 = "i32"
    case int8 = "i8"
    case uint8 = "u8"

    /// Bytes one element occupies in memory.
    ///
    /// Decode is bandwidth-bound — measured fp16 GEMV reaches 54-59 GB/s, which
    /// is 96-104% of the GPU's peak read — so this number, multiplied by the
    /// weight count, *is* the decode cost model. Nothing else in the pipeline
    /// moves the token rate.
    public var byteWidth: Int {
        switch self {
        case .float32, .int32: 4
        case .float16, .bfloat16: 2
        case .int8, .uint8: 1
        }
    }

    /// Whether values of this type carry a fractional part.
    ///
    /// Used to reject an accumulator choice that would silently truncate, and
    /// to pick the right reference path in the correctness oracle.
    public var isFloatingPoint: Bool {
        switch self {
        case .float32, .float16, .bfloat16: true
        case .int32, .int8, .uint8: false
        }
    }

    /// Bytes needed for `count` contiguous elements.
    ///
    /// Deliberately `Int` throughout: a 128k-vocab embedding at 4096 wide in
    /// fp16 is already 1 GiB, and the Metal single-allocation ceiling measured
    /// on this machine is 8.888 GiB, so intermediate arithmetic in a narrower
    /// type would overflow inside the range the engine must handle.
    public func byteCount(forElements count: Int) -> Int {
        count * byteWidth
    }
}

extension TensorDataType: CodingKeyRepresentable {
    /// Lets a calibration file key its per-precision rates by name — `"f16":
    /// 3046.0` — instead of the array-of-pairs Swift would otherwise emit for a
    /// dictionary with a non-string key. The file is meant to be read and
    /// edited by whoever ran the probes.
    public var codingKey: any CodingKey { StringCodingKey(rawValue) }

    public init?<K: CodingKey>(codingKey: K) {
        self.init(rawValue: codingKey.stringValue)
    }
}

/// A `CodingKey` that is just a string, for dictionary keys that already are.
private struct StringCodingKey: CodingKey {
    let stringValue: String
    var intValue: Int? { nil }
    init(_ stringValue: String) { self.stringValue = stringValue }
    init?(stringValue: String) { self.stringValue = stringValue }
    init?(intValue: Int) { nil }
}
