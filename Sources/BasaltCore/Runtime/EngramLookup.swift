public import Foundation

#if canImport(Darwin)
    import Darwin
#elseif canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

/// Conditional Memory / Engram N-gram Hash Per-Layer Embedding configuration
/// (Cheng et al. / DeepSeek-AI, arXiv:2601.07372; `qwen4exp` `ple.*`).
///
/// Validates every invariant from `llama.cpp/src/models/qwen4exp.cpp` at load time so corrupt or hostile
/// checkpoints fail with typed `EngineError` rather than out-of-bounds table reads.
public struct EngramConfig: Sendable, Hashable {
    public let ngramSize: Int
    public let headsPerNgram: Int
    public let multipliers: [Int64]
    public let headOffsets: [Int]
    public let headVocabSizes: [Int]
    public let layers: [Int]
    public let tableSize: Int
    public let convKernelSize: Int

    /// Total hash heads across N-gram orders `2 ... ngramSize` (`(ngramSize - 1) * headsPerNgram`).
    public var totalHeads: Int { (ngramSize - 1) * headsPerNgram }

    public init(
        ngramSize: Int,
        headsPerNgram: Int,
        multipliers: [Int64],
        headOffsets: [Int],
        headVocabSizes: [Int],
        layers: [Int],
        tableSize: Int,
        convKernelSize: Int = 4
    ) throws(EngineError) {
        guard ngramSize >= 2, ngramSize <= 8 else {
            throw EngineError.malformedField("ple.ngram_size = \(ngramSize) must be in 2...8")
        }
        guard headsPerNgram >= 1 else {
            throw EngineError.malformedField("ple.heads_per_ngram = \(headsPerNgram) must be >= 1")
        }
        let expectedHeads = (ngramSize - 1) * headsPerNgram
        guard multipliers.count == ngramSize else {
            throw EngineError.malformedField(
                "ple.multipliers count \(multipliers.count) != ngramSize \(ngramSize)")
        }
        guard headOffsets.count == expectedHeads, headVocabSizes.count == expectedHeads else {
            throw EngineError.malformedField(
                "ple headOffsets (\(headOffsets.count)) and headVocabSizes (\(headVocabSizes.count)) must equal \(expectedHeads)"
            )
        }
        guard tableSize > 0, tableSize <= Int(Int32.max) else {
            throw EngineError.malformedField("ple.table_size = \(tableSize) must be in 1...Int32.max")
        }
        // Verify non-overlapping in-bounds [offset, offset + vocabSize) intervals (matching llama.cpp qwen4exp.cpp).
        var intervals: [(start: Int, end: Int)] = []
        intervals.reserveCapacity(expectedHeads)
        for h in 0 ..< expectedHeads {
            let start = headOffsets[h]
            let size = headVocabSizes[h]
            guard start >= 0, size > 0 else {
                throw EngineError.malformedField("ple head \(h) has invalid range start=\(start) size=\(size)")
            }
            let (end, overflow) = start.addingReportingOverflow(size)
            guard !overflow, end <= tableSize else {
                throw EngineError.malformedField(
                    "ple head \(h) range [\(start), \(end)) exceeds tableSize \(tableSize)")
            }
            intervals.append((start, end))
        }
        intervals.sort { $0.start < $1.start }
        for i in 1 ..< intervals.count where intervals[i].start < intervals[i - 1].end {
            throw EngineError.malformedField(
                "ple head ranges overlap at \(intervals[i - 1].end) > \(intervals[i].start)")
        }
        self.ngramSize = ngramSize
        self.headsPerNgram = headsPerNgram
        self.multipliers = multipliers
        self.headOffsets = headOffsets
        self.headVocabSizes = headVocabSizes
        self.layers = layers
        self.tableSize = tableSize
        self.convKernelSize = Swift.max(1, convKernelSize)
    }

    /// Parses `<family>.ple.*` metadata from a GGUF checkpoint, returning `nil` if absent.
    public static func resolve(from metadata: ModelMetadata, family: String) throws(EngineError) -> Self? {
        guard let ngram = metadata["\(family).ple.ngram_size"]?.intValue else { return nil }
        let heads = metadata["\(family).ple.heads_per_ngram"]?.intValue ?? 0
        let multipliers = (metadata["\(family).ple.multipliers"]?.arrayValue ?? []).compactMap(\.intValue)
            .map(Int64.init)
        let offsets = metadata["\(family).ple.head_offsets"]?.intArrayValue ?? []
        let vocabSizes = metadata["\(family).ple.head_vocab_sizes"]?.intArrayValue ?? []
        let layers = metadata["\(family).ple.layers"]?.intArrayValue ?? []
        let tableSize = metadata["\(family).ple.table_size"]?.intValue ?? 0
        let conv = metadata["\(family).ple.conv_kernel"]?.intValue ?? 4
        return try Self(
            ngramSize: ngram, headsPerNgram: heads, multipliers: multipliers,
            headOffsets: offsets, headVocabSizes: vocabSizes, layers: layers,
            tableSize: tableSize, convKernelSize: conv)
    }
}

/// Deterministic O(1) N-gram multiplicative-XOR hash lookup and `F_NOCACHE` direct-I/O row reader for Engram tables.
/// Because lookup addresses depend only on token IDs, row reads can be prefetched straight from SSD during layer 0
/// (~4 KiB/token) without holding multi-gigabyte Engram tables in unified RAM.
public enum EngramLookup {
    /// Computes the `config.totalHeads` table row indices for `position` within `tokens` (padded with `padTokenID`
    /// before index 0). Guaranteed to lie strictly inside `0 ..< config.tableSize`.
    public static func hashIndices(
        tokens: [Int], position: Int, config: EngramConfig, padTokenID: Int = 0
    ) -> [Int] {
        var result: [Int] = []
        result.reserveCapacity(config.totalHeads)
        var headIdx = 0
        for order in 2 ... config.ngramSize {
            var mixed: UInt64 = 0
            for k in 0 ..< order {
                let tokIdx = position - k
                let tok = (tokIdx >= 0 && tokIdx < tokens.count) ? tokens[tokIdx] : padTokenID
                let mult = UInt64(bitPattern: config.multipliers[k])
                mixed ^= UInt64(bitPattern: Int64(tok)) &* mult
            }
            for _ in 0 ..< config.headsPerNgram {
                let mod = UInt64(config.headVocabSizes[headIdx])
                let slot = Int(mixed % mod)
                result.append(config.headOffsets[headIdx] + slot)
                headIdx += 1
            }
        }
        return result
    }
}

/// Direct-I/O (`F_NOCACHE` `pread`) row reader for SSD-resident Engram embedding tables.
public final class EngramTableReader: Sendable {
    private let path: String
    private let fd: Int32
    private let fileByteCount: Int
    private let baseOffset: Int
    private let rowByteCount: Int
    private let rowElements: Int
    private let quantisation: QuantisationScheme
    public let rowCount: Int

    public init(url: URL, descriptor: TensorDescriptor, baseOffset: Int = 0) throws(EngineError) {
        guard descriptor.shape.dimensions.count == 2 else {
            throw EngineError.invalidShape(dimensions: descriptor.shape.dimensions)
        }
        let cols = descriptor.shape.dimensions[0]
        let rows = descriptor.shape.dimensions[1]
        let rowBytes = try descriptor.quantisation.byteCount(forElements: cols)
        let fd = unsafe open(url.path, O_RDONLY | O_CLOEXEC)
        guard fd >= 0 else { throw EngineError.unreadableFile(path: url.path, errno: errno) }
        var st = stat()
        guard unsafe fstat(fd, &st) == 0 else {
            let err = errno
            close(fd)
            throw EngineError.unreadableFile(path: url.path, errno: err)
        }
        #if canImport(Darwin)
            _ = fcntl(fd, F_NOCACHE, 1)
        #endif
        self.path = url.path
        self.fd = fd
        self.fileByteCount = Int(st.st_size)
        self.baseOffset = baseOffset + descriptor.dataOffset
        self.rowByteCount = rowBytes
        self.rowElements = cols
        self.quantisation = descriptor.quantisation
        self.rowCount = rows
    }

    deinit { close(fd) }

    /// Reads and dequantises the requested `rowIndices` directly from SSD via `pread` and concatenates them into `[rowIndices.count * rowElements]`.
    public func gatherRows(_ rowIndices: [Int]) throws(EngineError) -> [Float] {
        var output = [Float](repeating: 0, count: rowIndices.count * rowElements)
        let rowShape = try TensorShape([rowElements])
        var rowTensor = MutableTensor(dataType: .float32, shape: rowShape)
        var raw = Data(count: rowByteCount)
        for (slot, rowIndex) in rowIndices.enumerated() {
            guard rowIndex >= 0, rowIndex < rowCount else {
                throw EngineError.shapeMismatch(expected: [rowCount], actual: [rowIndex])
            }
            let fileOffset = baseOffset + rowIndex * rowByteCount
            guard fileOffset >= 0, fileOffset + rowByteCount <= fileByteCount else {
                throw EngineError.truncatedFile(
                    path: path, needed: fileOffset + rowByteCount, available: fileByteCount)
            }
            var remaining = rowByteCount
            var cursor = 0
            while remaining > 0 {
                let n: Int = unsafe raw.withUnsafeMutableBytes { buf in
                    guard let base = buf.baseAddress else { return -1 }
                    return unsafe pread(fd, base.advanced(by: cursor), remaining, off_t(fileOffset + cursor))
                }
                if n < 0 {
                    if errno == EINTR { continue }
                    throw EngineError.unreadableFile(path: path, errno: errno)
                }
                if n == 0 {
                    throw EngineError.truncatedFile(
                        path: path, needed: fileOffset + rowByteCount, available: fileOffset + cursor)
                }
                cursor += n
                remaining -= n
            }
            let desc = try TensorDescriptor(
                name: "engram[\(rowIndex)]", shape: rowShape, quantisation: quantisation, dataOffset: 0)
            try BlockDequantiser.dequantise(try TensorView(descriptor: desc, bytes: raw), into: &rowTensor)
            rowTensor.withSpan(of: Float.self) { vals in
                let dstBase = slot * rowElements
                for i in 0 ..< rowElements { output[dstBase + i] = vals[i] }
            }
        }
        return output
    }
}
