import Foundation
import BasaltCore

/// Parses a `.safetensors` file's header.
///
/// The format is deliberately dull: a little-endian `UInt64` header length,
/// that many bytes of JSON mapping each tensor name to a dtype, a shape, and a
/// `[start, end)` byte range, and then the data. There is no alignment rule and
/// no per-tensor metadata beyond that, which is the format's virtue — a header
/// that cannot describe a layout cannot describe it wrongly.
///
/// Shapes are stated outermost-first, opposite to GGUF. They are reversed on
/// the way in so exactly one convention exists past this boundary.
struct SafetensorsFile: Sendable {
    /// One entry from the header.
    struct Entry: Sendable {
        let name: String
        /// Extents as the file states them, outermost first.
        let shape: [Int]
        let dtype: String
        let byteOffset: Int
        let byteCount: Int
    }

    let file: MappedFile

    /// Byte offset where the data section begins: eight bytes of length plus
    /// the JSON header. Every entry's offsets are relative to this.
    let dataOffset: Int

    /// Entries in the order the header listed them.
    let entries: [Entry]

    /// The header's own `__metadata__` object, which MLX uses only to stamp
    /// `format: mlx`.
    let headerMetadata: [String: String]

    /// The largest header this parser will read.
    ///
    /// A 649-tensor model has a 71 KiB header; a corrupt length field otherwise
    /// asks for an arbitrary allocation before anything can check it.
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
        // Every tensor in an MLX checkpoint has an even byte size — fp16 and
        // fp32 elements, and 4-bit weights packed into whole `U32` words — so
        // every tensor's offset is even exactly when the data section starts
        // even. The GPU kernels read the quantisation's scale and bias planes
        // as typed halves on the strength of this, and a misaligned typed load
        // is undefined behaviour, so an odd start is refused by name rather
        // than dereferenced. The reference safetensors writers pad the header
        // to eight bytes; a file that does not is hand-rolled.
        guard dataOffset % 2 == 0 else {
            throw EngineError.malformedField(
                "safetensors data section starts at odd offset \(dataOffset); "
                    + "the engine reads fp16 tensors as typed halves")
        }

        // Decoded through `JSONValue` rather than `JSONSerialization`, so no
        // `Any` and no dynamic cast reaches the rest of the parser: a header
        // entry that is the wrong shape fails here, naming the tensor.
        let root: JSONValue
        do {
            root = try JSONDecoder().decode(JSONValue.self, from: headerBytes)
        } catch {
            throw EngineError.malformedField("safetensors header is not JSON: \(error)")
        }
        guard let object = root.objectValue else {
            throw EngineError.malformedField("safetensors header is not a JSON object")
        }

        var parsed: [Entry] = []
        parsed.reserveCapacity(object.count)
        var metadata: [String: String] = [:]
        // JSON objects are unordered and the header's original order is not
        // recoverable, so sorting by name gives a stable, reproducible listing
        // instead of whatever the dictionary happens to yield.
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
            // Every bound is checked before it is used as an offset: this file
            // is untrusted input, and a negative or reversed range would become
            // an out-of-range slice of the mapping.
            guard start >= 0, end >= start, dataOffset + end <= file.byteCount else {
                throw EngineError.truncatedFile(
                    path: url.path, needed: dataOffset &+ end, available: file.byteCount)
            }
            parsed.append(
                Entry(
                    name: key, shape: shape, dtype: dtype, byteOffset: start,
                    byteCount: end - start))
        }
        entries = parsed
        headerMetadata = metadata
    }

    /// Whether a file looks like safetensors without parsing it.
    ///
    /// Reads the length prefix and checks that a JSON object begins right
    /// after it. Cheap, and enough to tell it apart from GGUF, from a PyTorch
    /// pickle, and from a truncated download.
    static func looksLikeSafetensors(at url: URL) -> Bool {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return false }
        defer { try? handle.close() }
        guard let head = try? handle.read(upToCount: 9), head.count == 9 else { return false }
        var length: UInt64 = 0
        for index in 0..<8 {
            length |= UInt64(head[head.startIndex + index]) &<< (8 * index)
        }
        guard length > 0, length <= UInt64(maximumHeaderBytes) else { return false }
        return head[head.startIndex + 8] == UInt8(ascii: "{")
    }

    /// The engine's element type for a safetensors dtype name.
    static func dataType(for dtype: String) -> TensorDataType? {
        switch dtype {
        case "F32": .float32
        case "F16": .float16
        case "BF16": .bfloat16
        case "I32": .int32
        case "I8": .int8
        // MLX packs quantised weights into `U32` words. The engine has no
        // unsigned-32 element type because nothing consumes one as a value;
        // the packing is described by the quantisation instead.
        case "U8", "BOOL": .uint8
        default: nil
        }
    }
}
