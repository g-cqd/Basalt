import BasaltCore

/// The type tag on a GGUF metadata value.
///
/// Thirteen tags, of which the twelve scalar ones collapse to four cases in
/// ``MetadataValue``. The widths still have to be *read* correctly — a `uint16`
/// and a `uint32` are two bytes apart in the stream, and misreading one shifts
/// every later key — so they survive here even though they do not survive the
/// format boundary.
enum GGUFValueType: UInt32, Sendable {
    case uint8 = 0
    case int8 = 1
    case uint16 = 2
    case int16 = 3
    case uint32 = 4
    case int32 = 5
    case float32 = 6
    case bool = 7
    case string = 8
    case array = 9
    case uint64 = 10
    case int64 = 11
    case float64 = 12

    /// Reads one value of this type at the reader's cursor.
    ///
    /// - Parameter depth: recursion guard. GGUF permits arrays of arrays and a
    ///   corrupt file can claim arbitrarily deep nesting; without a bound the
    ///   parser recurses until the stack is gone, which on a malformed download
    ///   is a crash rather than an error.
    static func readValue(
        type: GGUFValueType, from reader: inout ByteReader, depth: Int = 0
    ) throws(EngineError) -> MetadataValue {
        guard depth < 8 else {
            throw EngineError.malformedField("metadata array nested deeper than 8")
        }
        switch type {
        case .uint8: return .unsignedInteger(UInt64(try reader.readInteger(UInt8.self)))
        case .uint16: return .unsignedInteger(UInt64(try reader.readInteger(UInt16.self)))
        case .uint32: return .unsignedInteger(UInt64(try reader.readInteger(UInt32.self)))
        case .uint64: return .unsignedInteger(try reader.readInteger(UInt64.self))
        case .int8: return .integer(Int64(try reader.readInteger(Int8.self)))
        case .int16: return .integer(Int64(try reader.readInteger(Int16.self)))
        case .int32: return .integer(Int64(try reader.readInteger(Int32.self)))
        case .int64: return .integer(try reader.readInteger(Int64.self))
        case .float32: return .float(Double(try reader.readFloat32()))
        case .float64: return .float(try reader.readFloat64())
        case .bool: return .boolean(try reader.readUInt8() != 0)
        case .string: return .string(try reader.readLengthPrefixedString())
        case .array:
            let rawElement = try reader.readInteger(UInt32.self)
            guard let element = GGUFValueType(rawValue: rawElement) else {
                throw EngineError.malformedField("array element type \(rawElement)")
            }
            let count = try reader.readInteger(UInt64.self)
            // A length is only credible if the file has at least one byte per
            // element left. Checking here rather than at the first short read
            // means a corrupt count cannot ask for a 10^18-element array before
            // it fails.
            guard count <= UInt64(reader.remaining) else {
                throw EngineError.truncatedFile(
                    path: reader.path, needed: Int(clamping: count), available: reader.remaining)
            }
            var values: [MetadataValue] = []
            values.reserveCapacity(Int(count))
            for _ in 0..<count {
                values.append(try readValue(type: element, from: &reader, depth: depth + 1))
            }
            return .array(values)
        }
    }
}
