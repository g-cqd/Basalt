import Foundation

/// Builds a GGUF file byte by byte, so a test can state exactly what is wrong
/// with it.
///
/// **Why a writer and not a fixture.** Every hostile-input test needs a file
/// that is *almost* right: a real header with one field corrupted, one length
/// that overruns, one offset that overlaps. Truncating a real checkpoint gives
/// only one of those shapes, and editing one by hand gives none of them
/// repeatably. This assembles a valid file from parts and lets a caller replace
/// any single part, so the failure a test provokes is the one it named.
///
/// Nothing here is clever: the layout is the four-byte magic, a version, a
/// tensor count, a metadata-pair count, the pairs, the descriptors, padding to
/// `general.alignment`, and the data. Written the long way round so that a
/// change to the parser cannot be mirrored here by accident.
struct GGUFHeaderWriter {
    /// One metadata pair, already reduced to a type tag and its encoded bytes.
    struct Pair {
        let key: String
        let type: UInt32
        let payload: Data
    }

    /// One tensor descriptor, with its extents innermost-first as GGUF states
    /// them.
    struct Descriptor {
        var name: String
        var dimensions: [UInt64]
        var type: UInt32
        var offset: UInt64
        /// Bytes this tensor occupies in the data section, which the caller
        /// states rather than derives so a test can make them disagree.
        var byteCount: Int
    }

    var version: UInt32 = 3
    var magic: [UInt8] = [0x47, 0x47, 0x55, 0x46]
    var pairs: [Pair] = []
    var descriptors: [Descriptor] = []
    var alignment = 32
    /// Overrides the tensor count written into the header, for a file that lies
    /// about how many descriptors follow.
    var declaredTensorCount: UInt64?
    /// Overrides the metadata-pair count the same way.
    var declaredPairCount: UInt64?
    /// Bytes appended after the data section, so a test can make the file
    /// longer than its tensors need.
    var trailingBytes = 0

    /// The most data this writer will actually put behind the header.
    ///
    /// A test that states an absurd offset — the whole point of several below —
    /// asks for a data section that cannot be allocated, and a writer that
    /// obliged would kill the process before the parser saw the file. The cap
    /// makes such a file *short*, which is exactly what the parser must refuse.
    static let dataSectionLimit = 1 << 20

    // MARK: - Values

    static func string(_ key: String, _ value: String) -> Pair {
        Pair(key: key, type: 8, payload: lengthPrefixed(value))
    }

    static func uint32(_ key: String, _ value: UInt32) -> Pair {
        Pair(key: key, type: 4, payload: littleEndian(value))
    }

    static func uint64(_ key: String, _ value: UInt64) -> Pair {
        Pair(key: key, type: 10, payload: littleEndian(value))
    }

    /// A *signed* 32-bit value, which is the only way a file can state a
    /// negative number a reader will read back as one.
    static func int32(_ key: String, _ value: Int32) -> Pair {
        Pair(key: key, type: 5, payload: littleEndian(value))
    }

    static func float32(_ key: String, _ value: Float) -> Pair {
        Pair(key: key, type: 6, payload: littleEndian(value.bitPattern))
    }

    static func bool(_ key: String, _ value: Bool) -> Pair {
        Pair(key: key, type: 7, payload: Data([value ? 1 : 0]))
    }

    /// An array whose element type and count are stated separately from its
    /// contents, so a test can make the three disagree.
    static func array(
        _ key: String, elementType: UInt32, count: UInt64, elements: Data
    ) -> Pair {
        var payload = littleEndian(elementType)
        payload.append(littleEndian(count))
        payload.append(elements)
        return Pair(key: key, type: 9, payload: payload)
    }

    static func stringArray(_ key: String, _ values: [String]) -> Pair {
        var elements = Data()
        for value in values { elements.append(lengthPrefixed(value)) }
        return array(
            key, elementType: 8, count: UInt64(values.count), elements: elements)
    }

    // MARK: - Assembly

    /// The whole file.
    ///
    /// - Complexity: O(*n*) in the bytes produced.
    func data() -> Data {
        var bytes = Data(magic)
        bytes.append(Self.littleEndian(version))
        bytes.append(Self.littleEndian(declaredTensorCount ?? UInt64(descriptors.count)))
        bytes.append(Self.littleEndian(declaredPairCount ?? UInt64(pairs.count)))
        for pair in pairs {
            bytes.append(Self.lengthPrefixed(pair.key))
            bytes.append(Self.littleEndian(pair.type))
            bytes.append(pair.payload)
        }
        for descriptor in descriptors {
            bytes.append(Self.lengthPrefixed(descriptor.name))
            bytes.append(Self.littleEndian(UInt32(descriptor.dimensions.count)))
            for extent in descriptor.dimensions { bytes.append(Self.littleEndian(extent)) }
            bytes.append(Self.littleEndian(descriptor.type))
            bytes.append(Self.littleEndian(descriptor.offset))
        }
        // The parser aligns from the *file's* start, so the padding is measured
        // from there and not from the header's length.
        if alignment > 0 {
            let padding = (alignment - bytes.count % alignment) % alignment
            bytes.append(Data(repeating: 0, count: padding))
        }
        // Clamped rather than converted: an offset a test made absurd on purpose
        // is not a request for that many bytes.
        let ends = descriptors.map { descriptor -> Int in
            let start = Int(clamping: descriptor.offset)
            let (end, overflow) = start.addingReportingOverflow(descriptor.byteCount)
            return overflow ? Int.max : end
        }
        let needed = Swift.min(ends.max() ?? 0, Self.dataSectionLimit)
        bytes.append(Data(repeating: 0, count: Swift.max(needed, 0) + trailingBytes))
        return bytes
    }

    /// Writes the file to a temporary path and hands it to `body`.
    ///
    /// - Complexity: O(*n*) in the bytes written.
    func withTemporaryFile<T>(_ body: (URL) throws -> T) throws -> T {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("gguf-\(UUID().uuidString).gguf")
        defer { try? FileManager.default.removeItem(at: url) }
        try data().write(to: url)
        return try body(url)
    }

    /// The same, for a caller that has already assembled its own bytes.
    static func withTemporaryFile<T>(_ bytes: Data, _ body: (URL) throws -> T) throws -> T {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("gguf-\(UUID().uuidString).gguf")
        defer { try? FileManager.default.removeItem(at: url) }
        try bytes.write(to: url)
        return try body(url)
    }

    // MARK: - Encoding primitives

    static func littleEndian<T: FixedWidthInteger>(_ value: T) -> Data {
        var remaining = value.littleEndian
        var bytes = Data(capacity: MemoryLayout<T>.size)
        for _ in 0 ..< MemoryLayout<T>.size {
            bytes.append(UInt8(truncatingIfNeeded: remaining))
            remaining >>= 8
        }
        return bytes
    }

    static func lengthPrefixed(_ value: String) -> Data {
        var bytes = littleEndian(UInt64(value.utf8.count))
        bytes.append(contentsOf: value.utf8)
        return bytes
    }

    /// A header for a two-block llama that a loader accepts, as the starting
    /// point every corruption is applied to.
    ///
    /// Deliberately the smallest file the architecture reader will take: one
    /// tensor, four scalars, nothing optional. A test that adds a field to this
    /// is stating that the field matters.
    static func minimalLlama(
        family: String = "llama", tensorName: String = "token_embd.weight",
        dimensions: [UInt64] = [64, 8], type: UInt32 = 0
    ) -> Self {
        var writer = Self()
        writer.pairs = [
            Self.string("general.architecture", family),
            Self.uint32("\(family).block_count", 2),
            Self.uint32("\(family).embedding_length", 64),
            Self.uint32("\(family).attention.head_count", 4)
        ]
        let elements = dimensions.reduce(UInt64(1), *)
        writer.descriptors = [
            Descriptor(
                name: tensorName, dimensions: dimensions, type: type, offset: 0,
                byteCount: Int(elements) * 4)
        ]
        return writer
    }
}
