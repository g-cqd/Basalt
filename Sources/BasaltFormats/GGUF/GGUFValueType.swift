import BasaltCore

/// Thirteen tags collapse to four ``MetadataValue`` cases, but the widths must still be read correctly here — a `uint16` and `uint32` are two bytes apart in the stream, and misreading one shifts every later key.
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

    /// `depth` bounds recursion: GGUF permits arrays of arrays, and an unbounded parser recurses until the stack is gone on a malformed file — a crash rather than an error.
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
                // Checked here (not at the first short read) so a corrupt count can't demand a 10^18-element array before failing.
                guard count <= UInt64(reader.remaining) else {
                    throw EngineError.truncatedFile(
                        path: reader.path, needed: Int(clamping: count), available: reader.remaining)
                }
                var values: [MetadataValue] = []
                values.reserveCapacity(Int(count))
                for _ in 0 ..< count {
                    values.append(try readValue(type: element, from: &reader, depth: depth + 1))
                }
                return .array(values)
        }
    }

    /// Skips one metadata value in `reader` without allocating Swift `String` or `[MetadataValue]` objects.
    /// Fixed-width arrays advance in O(1) arithmetic; string/nested arrays advance by byte length only.
    static func skipValue(
        type: GGUFValueType, from reader: inout ByteReader, depth: Int = 0
    ) throws(EngineError) {
        guard depth < 8 else {
            throw EngineError.malformedField("metadata array nested deeper than 8")
        }
        if let width = type.fixedByteWidth {
            try reader.skip(width)
            return
        }
        switch type {
            case .string:
                let length = try reader.readInteger(UInt64.self)
                guard let count = Int(exactly: length), count <= reader.remaining else {
                    throw EngineError.truncatedFile(
                        path: reader.path, needed: Int(clamping: length), available: reader.remaining)
                }
                try reader.skip(count)
            case .array:
                let rawElement = try reader.readInteger(UInt32.self)
                guard let element = GGUFValueType(rawValue: rawElement) else {
                    throw EngineError.malformedField("array element type \(rawElement)")
                }
                let count = try reader.readInteger(UInt64.self)
                guard count <= UInt64(reader.remaining) else {
                    throw EngineError.truncatedFile(
                        path: reader.path, needed: Int(clamping: count), available: reader.remaining)
                }
                if let elemWidth = element.fixedByteWidth {
                    let (total, overflow) = Int(count).multipliedReportingOverflow(by: elemWidth)
                    guard !overflow, total <= reader.remaining else {
                        throw EngineError.truncatedFile(
                            path: reader.path, needed: overflow ? Int.max : total, available: reader.remaining)
                    }
                    try reader.skip(total)
                } else {
                    for _ in 0 ..< count {
                        try skipValue(type: element, from: &reader, depth: depth + 1)
                    }
                }
            default:
                break
        }
    }

    private var fixedByteWidth: Int? {
        switch self {
            case .uint8, .int8, .bool: 1
            case .uint16, .int16: 2
            case .uint32, .int32, .float32: 4
            case .uint64, .int64, .float64: 8
            case .string, .array: nil
        }
    }
}
