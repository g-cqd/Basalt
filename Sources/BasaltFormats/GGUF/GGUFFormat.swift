public import BasaltCore
public import Foundation

/// Layout in order: 4-byte magic `GGUF`, version, tensor count, metadata-pair count, the pairs, one descriptor per tensor, padding to `general.alignment`, then the data.
/// v2 and v3 differ only in the signedness of a few metadata tags — the binary layout is identical, so both are accepted and anything else is refused by version rather than misparsed.
public enum GGUFFormat: ModelFormat {
    public static let formatIdentifier = "gguf"

    public static let supportedVersions: ClosedRange<UInt64> = 2 ... 3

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
        let shards = try resolveShardURLs(for: url)
        if shards.count > 1 {
            return try loadSharded(shardURLs: shards, sourcePath: shards[0].path)
        }
        let file = try MappedFile(contentsOf: url)
        let layout = try layout(of: file, path: url.path)
        return ModelWeights(
            format: formatIdentifier,
            sourcePath: url.path,
            architecture: try GGUFArchitecture.metadata(from: layout.metadata),
            tokenizer: tokenizerReference(in: layout.metadata),
            metadata: layout.metadata,
            placements: layout.descriptors.map {
                TensorPlacement(descriptor: $0, file: file, baseOffset: layout.dataOffset)
            })
    }

    /// Where a GGUF file's parts are: what the reader and ``GGUFWriter`` both walk.
    struct Layout {
        let metadata: ModelMetadata
        let descriptors: [TensorDescriptor]
        let alignment: Int
        /// Byte offset of the first tensor descriptor, just past the metadata.
        let tensorTableOffset: Int
        let dataOffset: Int
    }

    static func layout(of file: MappedFile, path: String) throws(EngineError) -> Layout {
        let url = URL(fileURLWithPath: path)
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
        // Every tensor descriptor is at least 25 bytes and every metadata pair at least 12, so a count larger than the file is corruption — checked before it sizes an array.
        guard tensorCount <= UInt64(file.byteCount / 25),
            metadataCount <= UInt64(file.byteCount / 12)
        else {
            throw EngineError.malformedField(
                "counts claim \(tensorCount) tensors and \(metadataCount) metadata pairs "
                    + "in \(file.byteCount) bytes")
        }

        var metadata = ModelMetadata()
        for _ in 0 ..< metadataCount {
            let key = try reader.readLengthPrefixedString()
            let rawType = try reader.readInteger(UInt32.self)
            guard let type = GGUFValueType(rawValue: rawType) else {
                throw EngineError.malformedField("metadata value type \(rawType) for key \(key)")
            }
            metadata[key] = try GGUFValueType.readValue(type: type, from: &reader)
        }
        let tensorTableOffset = reader.offset

        var descriptors: [TensorDescriptor] = []
        descriptors.reserveCapacity(Int(tensorCount))
        for _ in 0 ..< tensorCount {
            descriptors.append(try readTensorDescriptor(from: &reader))
        }

        let alignment = metadata.int(["general.alignment"], default: defaultAlignment)
        guard alignment > 0, alignment % 8 == 0 else {
            throw EngineError.malformedField("general.alignment = \(alignment)")
        }
        try reader.align(to: alignment)
        let dataOffset = reader.offset

        // Checked against the real file length now, not when first read, so a truncated download fails at load naming the tensor that doesn't fit.
        for descriptor in descriptors {
            let (start, startOverflow) = dataOffset.addingReportingOverflow(descriptor.dataOffset)
            let (end, endOverflow) = start.addingReportingOverflow(descriptor.byteCount)
            guard !startOverflow, !endOverflow, end <= file.byteCount else {
                throw EngineError.truncatedFile(
                    path: url.path, needed: startOverflow || endOverflow ? Int.max : end,
                    available: file.byteCount)
            }
        }

        return Layout(
            metadata: metadata, descriptors: descriptors, alignment: alignment,
            tensorTableOffset: tensorTableOffset, dataOffset: dataOffset)
    }

    /// One tensor descriptor: name, rank, extents innermost-first, type tag, offset into the data section.
    private static func readTensorDescriptor(
        from reader: inout ByteReader
    ) throws(EngineError) -> TensorDescriptor {
        let name = try reader.readLengthPrefixedString(maximumLength: 4096)
        let rank = try reader.readInteger(UInt32.self)
        // `GGML_MAX_DIMS` is 4; a larger rank is corruption that would otherwise consume the rest of the header as extents.
        guard rank <= 4 else {
            throw EngineError.malformedField("tensor \(name) claims rank \(rank)")
        }
        var dimensions: [Int] = []
        dimensions.reserveCapacity(Int(rank))
        for _ in 0 ..< rank {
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

    /// Always embedded when `tokenizer.ggml.model` is present; the vocabulary stays in `metadata` rather than being copied out, since it can be tens of megabytes a shape-only caller shouldn't pay for.
    static func tokenizerReference(in metadata: ModelMetadata) -> TokenizerReference {
        guard let model = metadata["tokenizer.ggml.model"]?.stringValue else { return .absent }
        return .embedded(model: model)
    }
}
