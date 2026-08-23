import Foundation
import BasaltCore

/// Reads a GGUF v2 or v3 file into ``ModelWeights``.
///
/// The layout, in order: the four-byte magic `GGUF`, a version, a tensor count,
/// a metadata-pair count, the pairs, one descriptor per tensor, padding to
/// `general.alignment`, and then the data. Nothing here reads the data — a
/// 3.5 GiB model loads by touching about a megabyte of header, and the weights
/// are faulted in when a kernel first walks them.
///
/// v2 and v3 differ only in that v3 fixed the signedness of a few metadata
/// tags; the binary layout this parser walks is identical, so both are accepted
/// and anything else is refused by version rather than misparsed.
public enum GGUFFormat: ModelFormat {
    public static let formatIdentifier = "gguf"

    /// Versions whose layout this parser implements.
    public static let supportedVersions: ClosedRange<UInt64> = 2...3

    /// `GGUF` in ASCII, little-endian as a `UInt32`.
    static let magic: UInt32 = 0x4655_4747

    /// Bytes the data section is padded to when the file does not say.
    static let defaultAlignment = 32

    public static func canLoad(at url: URL) -> Bool {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return false }
        defer { try? handle.close() }
        guard let head = try? handle.read(upToCount: 4), head.count == 4 else { return false }
        return head.elementsEqual([0x47, 0x47, 0x55, 0x46])
    }

    public static func load(at url: URL) throws(EngineError) -> ModelWeights {
        let file = try MappedFile(contentsOf: url)
        var reader = file.reader()

        guard try reader.readInteger(UInt32.self) == magic else {
            throw EngineError.unrecognisedFormat(path: url.path)
        }
        let version = UInt64(try reader.readInteger(UInt32.self))
        guard supportedVersions.contains(version) else {
            throw EngineError.unsupportedVersion(found: version, supported: supportedVersions)
        }
        let tensorCount = try reader.readInteger(UInt64.self)
        let metadataCount = try reader.readInteger(UInt64.self)
        // Both counts are bounded by the file: every tensor descriptor is at
        // least 25 bytes and every metadata pair at least 12, so a count larger
        // than the file is corruption and must fail before it is used to size
        // an array.
        guard tensorCount <= UInt64(file.byteCount / 25),
            metadataCount <= UInt64(file.byteCount / 12)
        else {
            throw EngineError.malformedField(
                "counts claim \(tensorCount) tensors and \(metadataCount) metadata pairs "
                    + "in \(file.byteCount) bytes")
        }

        var metadata = ModelMetadata()
        for _ in 0..<metadataCount {
            let key = try reader.readLengthPrefixedString()
            let rawType = try reader.readInteger(UInt32.self)
            guard let type = GGUFValueType(rawValue: rawType) else {
                throw EngineError.malformedField("metadata value type \(rawType) for key \(key)")
            }
            metadata[key] = try GGUFValueType.readValue(type: type, from: &reader)
        }

        var descriptors: [TensorDescriptor] = []
        descriptors.reserveCapacity(Int(tensorCount))
        for _ in 0..<tensorCount {
            descriptors.append(try readTensorDescriptor(from: &reader))
        }

        let alignment = metadata.int(["general.alignment"], default: defaultAlignment)
        guard alignment > 0, alignment % 8 == 0 else {
            throw EngineError.malformedField("general.alignment = \(alignment)")
        }
        try reader.align(to: alignment)
        let dataOffset = reader.offset

        // Every tensor is checked against the real file length now rather than
        // when it is first read, so a truncated download fails at load with the
        // name of the tensor that does not fit.
        for descriptor in descriptors {
            let end = dataOffset + descriptor.dataOffset + descriptor.byteCount
            guard end <= file.byteCount else {
                throw EngineError.truncatedFile(
                    path: url.path, needed: end, available: file.byteCount)
            }
        }

        return ModelWeights(
            format: formatIdentifier,
            sourcePath: url.path,
            architecture: try GGUFArchitecture.metadata(from: metadata),
            tokenizer: tokenizerReference(in: metadata),
            metadata: metadata,
            placements: descriptors.map {
                TensorPlacement(descriptor: $0, file: file, baseOffset: dataOffset)
            })
    }

    /// One tensor descriptor: name, rank, extents innermost-first, type tag,
    /// offset into the data section.
    private static func readTensorDescriptor(
        from reader: inout ByteReader
    ) throws(EngineError) -> TensorDescriptor {
        let name = try reader.readLengthPrefixedString(maximumLength: 4096)
        let rank = try reader.readInteger(UInt32.self)
        // `GGML_MAX_DIMS` is 4. A larger rank is corruption, and reading it
        // would consume the rest of the header as extents.
        guard rank <= 4 else {
            throw EngineError.malformedField("tensor \(name) claims rank \(rank)")
        }
        var dimensions: [Int] = []
        dimensions.reserveCapacity(Int(rank))
        for _ in 0..<rank {
            let extent = try reader.readInteger(UInt64.self)
            guard let value = Int(exactly: extent) else {
                throw EngineError.malformedField("tensor \(name) extent \(extent)")
            }
            dimensions.append(value)
        }
        let type = GGMLType(raw: try reader.readInteger(UInt32.self))
        let offset = try reader.readInteger(UInt64.self)
        guard let dataOffset = Int(exactly: offset) else {
            throw EngineError.malformedField("tensor \(name) offset \(offset)")
        }
        return try TensorDescriptor(
            name: name,
            shape: try TensorShape(dimensions),
            quantisation: try type.quantisation(),
            dataOffset: dataOffset)
    }

    /// Where the tokenizer is.
    ///
    /// GGUF embeds the whole vocabulary in its own header, so the reference is
    /// always embedded when `tokenizer.ggml.model` is present. The tables stay
    /// in ``ModelWeights/metadata`` rather than being copied out, because a
    /// 49k-entry vocabulary is tens of megabytes of `String` and a caller that
    /// only wants the model's shape should not pay for it.
    private static func tokenizerReference(in metadata: ModelMetadata) -> TokenizerReference {
        guard let model = metadata["tokenizer.ggml.model"]?.stringValue else { return .absent }
        return .embedded(model: model)
    }
}
