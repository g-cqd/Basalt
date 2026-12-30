public import BasaltCore
public import Foundation

extension GGUFFormat {
    /// Lightweight GGUF inspection snapshot read directly from the header without allocating tens of megabytes
    /// of vocabulary/merge strings or building full `TensorPlacement` arrays.
    public struct HeaderSummary: Sendable {
        public let architecture: ArchitectureMetadata
        public let metadata: ModelMetadata
        public let parameterCount: Int64
        public let dominantQuantisation: String?
        public let fileByteCount: Int64
    }

    private static let skippedBulkMetadataKeys: Set<String> = [
        "tokenizer.ggml.merges",
        "tokenizer.ggml.scores",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.added_tokens"
    ]

    /// Reads GGUF metadata, architecture, and parameter count without decoding vocabulary/merge arrays
    /// (preserving `vocab_size` from the `tokenizer.ggml.tokens` array length header in O(1) memory).
    /// For multi-shard checkpoints (`*-00001-of-0000N.gguf`), aggregates parameter count and file bytes across all shards.
    public static func readHeader(at url: URL) throws(EngineError) -> HeaderSummary {
        let shards = try resolveShardURLs(for: url)
        if shards.count == 1 {
            return try readSingleHeader(at: shards[0])
        }
        let primary = try readSingleHeader(at: shards[0])
        var totalParams = primary.parameterCount
        var totalBytes = primary.fileByteCount
        for shard in shards.dropFirst() {
            let counts = try readShardCounts(at: shard)
            totalParams += counts.parameterCount
            totalBytes += counts.fileByteCount
        }
        return HeaderSummary(
            architecture: primary.architecture,
            metadata: primary.metadata,
            parameterCount: totalParams,
            dominantQuantisation: primary.dominantQuantisation,
            fileByteCount: totalBytes
        )
    }

    private static func readShardCounts(
        at url: URL
    ) throws(EngineError) -> (parameterCount: Int64, fileByteCount: Int64) {
        let parsed = try scanHeader(at: url)
        return (parsed.parameterCount, parsed.fileByteCount)
    }

    private static func readSingleHeader(at url: URL) throws(EngineError) -> HeaderSummary {
        let parsed = try scanHeader(at: url)
        let architecture = try GGUFArchitecture.metadata(from: parsed.metadata)
        return HeaderSummary(
            architecture: architecture,
            metadata: parsed.metadata,
            parameterCount: parsed.parameterCount,
            dominantQuantisation: parsed.dominantQuantisation,
            fileByteCount: parsed.fileByteCount
        )
    }

    private struct ScannedHeader {
        let metadata: ModelMetadata
        let parameterCount: Int64
        let dominantQuantisation: String?
        let fileByteCount: Int64
    }

    private static func scanHeader(at url: URL) throws(EngineError) -> ScannedHeader {
        let file = try MappedFile(contentsOf: url)
        var reader = file.reader()
        guard try reader.readInteger(UInt32.self) == magic else {
            throw EngineError.unrecognisedFormat(path: url.path)
        }
        let version = UInt64(try reader.readInteger(UInt32.self))
        guard supportedVersions.contains(version) else {
            throw EngineError.unsupportedVersion(found: version, supported: supportedVersions)
        }
        // Formally proved 24-byte GGUF header bounds pre-check (`al_basalt_gguf_validate_header`).
        if file.byteCount >= 24 {
            let prefixBytes = Array(file.bytes.prefix(24))
            guard AlBasaltBridge.validateGGUFHeader(prefixBytes) else {
                throw EngineError.malformedField("GGUF header failed verified bounds validation")
            }
        }
        let tensorCount = try reader.readInteger(UInt64.self)
        let metadataCount = try reader.readInteger(UInt64.self)
        guard tensorCount <= UInt64(file.byteCount / 25),
            metadataCount <= UInt64(file.byteCount / 12)
        else {
            throw EngineError.malformedField(
                "counts claim \(tensorCount) tensors and \(metadataCount) metadata pairs in \(file.byteCount) bytes")
        }

        var metadata = ModelMetadata()
        var tokenArrayCount: Int?
        for _ in 0 ..< metadataCount {
            let key = try reader.readLengthPrefixedString()
            let rawType = try reader.readInteger(UInt32.self)
            guard let type = GGUFValueType(rawValue: rawType) else {
                throw EngineError.malformedField("metadata value type \(rawType) for key \(key)")
            }
            if key == "tokenizer.ggml.tokens", type == .array {
                tokenArrayCount = try skipTokenArrayAndCount(from: &reader)
                continue
            }
            if skippedBulkMetadataKeys.contains(key) {
                try GGUFValueType.skipValue(type: type, from: &reader)
                continue
            }
            metadata[key] = try GGUFValueType.readValue(type: type, from: &reader)
        }

        if let tokenArrayCount, let family = metadata["general.architecture"]?.stringValue,
            metadata["\(family).vocab_size"] == nil
        {
            metadata["\(family).vocab_size"] = .integer(Int64(tokenArrayCount))
        }

        var paramCount: Int64 = 0
        var quantCounts: [String: Int] = [:]
        for _ in 0 ..< tensorCount {
            let desc = try readTensorDescriptorSummary(from: &reader)
            paramCount += Int64(desc.elementCount)
            if desc.rank >= 2 {
                quantCounts[desc.quantLabel, default: 0] += desc.elementCount
            }
        }
        let dominant = quantCounts.max(by: { $0.value < $1.value })?.key
        return ScannedHeader(
            metadata: metadata,
            parameterCount: paramCount,
            dominantQuantisation: dominant,
            fileByteCount: Int64(file.byteCount))
    }

    private static func skipTokenArrayAndCount(from reader: inout ByteReader) throws(EngineError) -> Int {
        let rawElement = try reader.readInteger(UInt32.self)
        guard let element = GGUFValueType(rawValue: rawElement) else {
            throw EngineError.malformedField("array element type \(rawElement)")
        }
        let count = try reader.readInteger(UInt64.self)
        guard count <= UInt64(reader.remaining), let intCount = Int(exactly: count) else {
            throw EngineError.truncatedFile(
                path: reader.path, needed: Int(clamping: count), available: reader.remaining)
        }
        for _ in 0 ..< intCount {
            try GGUFValueType.skipValue(type: element, from: &reader)
        }
        return intCount
    }

    private static func readTensorDescriptorSummary(
        from reader: inout ByteReader
    ) throws(EngineError) -> (rank: Int, elementCount: Int, quantLabel: String) {
        let name = try reader.readLengthPrefixedString(maximumLength: 4096)
        let rank = try reader.readInteger(UInt32.self)
        guard rank <= 4 else {
            throw EngineError.malformedField("tensor \(name) claims rank \(rank)")
        }
        var elements = 1
        for _ in 0 ..< rank {
            let extent = try reader.readInteger(UInt64.self)
            guard let value = Int(exactly: extent), value > 0 else {
                throw EngineError.malformedField("tensor \(name) extent \(extent)")
            }
            let (next, overflow) = elements.multipliedReportingOverflow(by: value)
            guard !overflow else { throw EngineError.malformedField("tensor \(name) element overflow") }
            elements = next
        }
        let type = GGMLType(raw: try reader.readInteger(UInt32.self))
        _ = try reader.readInteger(UInt64.self)  // dataOffset
        let quant = try type.quantisation()
        return (Int(rank), elements, String(describing: quant))
    }
}
