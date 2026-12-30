public import BasaltCore
public import Foundation

#if canImport(Darwin)
    import Darwin
#elseif canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

/// Secure multi-shard GGUF discovery and assembly (`<stem>-00001-of-0000N.gguf`, per `gguf.md`).
///
/// Security invariants:
/// - Shard count is strictly bounded (`1 ... 64`).
/// - Every discovered sibling resides in the exact same canonical parent directory as the input file.
/// - Every shard is verified non-symlink (`lstat`) before mapping so an untrusted GGUF filename or metadata
///   cannot trick the loader into reading arbitrary files outside the model directory.
/// - `split.no`, `split.count`, `split.tensors.count`, and global tensor-name uniqueness are validated up front.
extension GGUFFormat {
    static let maximumShardCount = 64

    /// Parsed `<stem>-XXXXX-of-YYYYY.gguf` shard identity.
    public struct ShardPattern: Sendable, Equatable {
        public let stem: String
        /// 1-based shard number from the filename (`1 ... total`).
        public let index: Int
        /// Total number of shards declared by the filename (`1 ... 64`).
        public let total: Int

        public init(stem: String, index: Int, total: Int) {
            self.stem = stem
            self.index = index
            self.total = total
        }
    }

    /// Parses `<stem>-XXXXX-of-YYYYY.gguf` from `filename`, returning `nil` for single-file GGUFs or invalid indices.
    public static func parseShardFilename(_ filename: String) -> ShardPattern? {
        guard filename.lowercased().hasSuffix(".gguf") else { return nil }
        let base = String(filename.dropLast(5))
        // Expected suffix: `-XXXXX-of-YYYYY` (15 ASCII characters).
        guard base.count > 15 else { return nil }
        let suffixStart = base.index(base.endIndex, offsetBy: -15)
        let suffix = base[suffixStart...]
        let chars = Array(suffix)
        guard chars[0] == "-", chars[6] == "-", chars[7] == "o", chars[8] == "f", chars[9] == "-" else {
            return nil
        }
        let idxStr = String(chars[1 ... 5])
        let totStr = String(chars[10 ... 14])
        guard idxStr.allSatisfy(\.isASCII), idxStr.allSatisfy(\.isNumber),
            totStr.allSatisfy(\.isASCII), totStr.allSatisfy(\.isNumber),
            let idx = Int(idxStr), let total = Int(totStr),
            total >= 2, total <= maximumShardCount, idx >= 1, idx <= total
        else { return nil }
        let stem = String(base[..<suffixStart])
        guard !stem.isEmpty else { return nil }
        return ShardPattern(stem: stem, index: idx, total: total)
    }

    /// Resolves and security-validates all shard URLs for `url`, returning `[url]` for single-file checkpoints.
    public static func resolveShardURLs(for url: URL) throws(EngineError) -> [URL] {
        guard let pattern = parseShardFilename(url.lastPathComponent) else {
            return [url]
        }
        let parent = url.deletingLastPathComponent().standardizedFileURL.resolvingSymlinksInPath()
        var urls: [URL] = []
        urls.reserveCapacity(pattern.total)
        for idx in 1 ... pattern.total {
            let name = "\(pattern.stem)-\(zeroPadded5(idx))-of-\(zeroPadded5(pattern.total)).gguf"
            let shardURL = parent.appendingPathComponent(name, isDirectory: false)
            guard shardURL.deletingLastPathComponent().standardizedFileURL.resolvingSymlinksInPath() == parent else {
                throw EngineError.malformedField("shard \(name) escapes parent directory")
            }
            try verifyRegularNonSymlink(at: shardURL)
            urls.append(shardURL)
        }
        return urls
    }

    private static func zeroPadded5(_ value: Int) -> String {
        let digits = String(value)
        return digits.count >= 5 ? digits : String(repeating: "0", count: 5 - digits.count) + digits
    }

    private static func verifyRegularNonSymlink(at url: URL) throws(EngineError) {
        var st = stat()
        guard unsafe lstat(url.path, &st) == 0 else {
            throw EngineError.unreadableFile(path: url.path, errno: errno)
        }
        let fileType = st.st_mode & S_IFMT
        guard fileType == S_IFREG else {
            throw EngineError.malformedField(
                "GGUF shard \(url.lastPathComponent) must be a regular non-symlink file")
        }
    }

    /// Loads a multi-shard GGUF checkpoint (`shardURLs.count >= 2`), validating split metadata and tensor uniqueness.
    static func loadSharded(shardURLs: [URL], sourcePath: String) throws(EngineError) -> ModelWeights {
        let total = shardURLs.count
        var mergedMetadata = ModelMetadata()
        var placements: [TensorPlacement] = []
        var seenTensors: Set<String> = []
        var declaredTotalTensors: Int?

        for (expectedIndex, shardURL) in shardURLs.enumerated() {
            let file = try MappedFile(contentsOf: shardURL, allowSymlinks: false)
            let layout = try layout(of: file, path: shardURL.path)
            if let splitNo = layout.metadata["split.no"]?.intValue, splitNo != expectedIndex {
                throw EngineError.malformedField(
                    "shard \(shardURL.lastPathComponent) declares split.no = \(splitNo), expected \(expectedIndex)")
            }
            if let splitCount = layout.metadata["split.count"]?.intValue, splitCount != total {
                throw EngineError.malformedField(
                    "shard \(shardURL.lastPathComponent) declares split.count = \(splitCount), expected \(total)")
            }
            if let expectedTensors = layout.metadata["split.tensors.count"]?.intValue {
                if let prior = declaredTotalTensors, prior != expectedTensors {
                    throw EngineError.malformedField(
                        "split.tensors.count mismatch across shards (\(prior) vs \(expectedTensors))")
                }
                declaredTotalTensors = expectedTensors
            }
            if expectedIndex == 0 {
                mergedMetadata = layout.metadata
            } else {
                for key in layout.metadata.keyOrder where mergedMetadata[key] == nil {
                    mergedMetadata[key] = layout.metadata[key]
                }
            }
            for descriptor in layout.descriptors {
                guard seenTensors.insert(descriptor.name).inserted else {
                    throw EngineError.malformedField(
                        "duplicate tensor \(descriptor.name) across GGUF shards")
                }
                placements.append(
                    TensorPlacement(descriptor: descriptor, file: file, baseOffset: layout.dataOffset))
            }
        }

        if let declaredTotalTensors, declaredTotalTensors != placements.count {
            throw EngineError.malformedField(
                "split.tensors.count = \(declaredTotalTensors) does not match loaded tensors (\(placements.count))")
        }

        return ModelWeights(
            format: formatIdentifier,
            sourcePath: sourcePath,
            architecture: try GGUFArchitecture.metadata(from: mergedMetadata),
            tokenizer: tokenizerReference(in: mergedMetadata),
            metadata: mergedMetadata,
            placements: placements)
    }
}
