import AemiJSON
import BasaltCore
import Foundation

/// Header: little-endian UInt64 length, then that many bytes of JSON (each tensor mapped to a dtype/shape/`[start,end)` byte range relative to the data section), then data; the format states no alignment rule. Shapes are outermost-first, reversed here to the engine's innermost-first convention.
struct SafetensorsFile: Sendable {
    struct Entry: Sendable {
        let name: String
        let shape: [Int]
        let dtype: String
        let byteOffset: Int
        let byteCount: Int
    }

    let file: MappedFile

    /// Byte offset where the data section begins (8 + header length); every entry's byte offsets are relative to this, not absolute.
    let dataOffset: Int

    let entries: [Entry]

    let headerMetadata: [String: String]

    /// Caps a corrupt length field from requesting an arbitrary allocation before anything can check it.
    static let maximumHeaderBytes = 256 << 20

    init(contentsOf url: URL) throws(EngineError) {
        file = try MappedFile(contentsOf: url)
        var reader = file.reader()
        let headerLength = try reader.readInteger(UInt64.self)
        guard headerLength > 0, headerLength <= UInt64(Self.maximumHeaderBytes),
            headerLength <= UInt64(file.byteCount - 8)
        else {
            throw EngineError.malformedField(
                "safetensors header length \(headerLength) in \(file.byteCount) bytes")
        }
        let headerBytes = try reader.readBytes(Int(headerLength))
        dataOffset = 8 + Int(headerLength)
        // Data section must start at an even offset: GPU kernels read scale/bias planes as typed halves, and a misaligned typed load is undefined behaviour.
        guard dataOffset % 2 == 0 else {
            throw EngineError.malformedField(
                "safetensors data section starts at odd offset \(dataOffset); "
                    + "the engine reads fp16 tensors as typed halves")
        }

        let root: JSONValue
        do {
            root = try AemiJSON.JSONDecoder().decode(JSONValue.self, from: [UInt8](headerBytes))
        } catch {
            throw EngineError.malformedField("safetensors header is not JSON: \(error)")
        }
        guard let object = root.objectValue else {
            throw EngineError.malformedField("safetensors header is not a JSON object")
        }

        var parsed: [Entry] = []
        parsed.reserveCapacity(object.count)
        var metadata: [String: String] = [:]
        for key in object.keys.sorted() {
            guard let value = object[key] else { continue }
            if key == "__metadata__" {
                for (metaKey, metaValue) in value.objectValue ?? [:] {
                    if let string = metaValue.stringValue { metadata[metaKey] = string }
                }
                continue
            }
            guard let field = value.objectValue,
                let dtype = field["dtype"]?.stringValue,
                let shape = field["shape"]?.arrayValue?.compactMap(\.intValue),
                shape.count == field["shape"]?.arrayValue?.count,
                let offsets = field["data_offsets"]?.arrayValue?.compactMap(\.intValue),
                offsets.count == 2
            else {
                throw EngineError.malformedField("safetensors entry \(key) is malformed")
            }
            guard shape.allSatisfy({ $0 >= 0 }) else {
                throw EngineError.invalidShape(dimensions: shape)
            }
            let start = offsets[0]
            let end = offsets[1]
            // Bounds checked before use as an offset: untrusted input, and a negative/reversed range would become an out-of-range slice of the mapping.
            let (required, overflow) = dataOffset.addingReportingOverflow(end)
            guard start >= 0, end >= start, !overflow, required <= file.byteCount else {
                throw EngineError.truncatedFile(
                    path: url.path, needed: overflow ? Int.max : required, available: file.byteCount)
            }
            parsed.append(
                Entry(
                    name: key, shape: shape, dtype: dtype, byteOffset: start,
                    byteCount: end - start))
        }
        entries = parsed
        headerMetadata = metadata
    }

    static func looksLikeSafetensors(at url: URL) -> Bool {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return false }
        defer { try? handle.close() }
        guard let head = try? handle.read(upToCount: 9), head.count == 9 else { return false }
        var length: UInt64 = 0
        for index in 0 ..< 8 {
            length |= UInt64(head[head.startIndex + index]) &<< (8 * index)
        }
        guard length > 0, length <= UInt64(maximumHeaderBytes) else { return false }
        return head[head.startIndex + 8] == UInt8(ascii: "{")
    }

    static func dataType(for dtype: String) -> TensorDataType? {
        switch dtype {
            case "F32": .float32
            case "F16": .float16
            case "BF16": .bfloat16
            case "I32": .int32
            case "I8": .int8
            case "U8", "BOOL": .uint8
            default: nil
        }
    }
}
