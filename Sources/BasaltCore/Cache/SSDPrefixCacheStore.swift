import AemiKernel
public import Foundation

#if canImport(Darwin)
    import Darwin
#elseif canImport(Glibc)
    import Glibc
#endif

/// Cold-SSD prefix-cache store (`BSKV v2`): persists attention KV planes (`f16`, `f32`, `kivi4`, `kivi2`,
/// `tq4`, `tq2`) plus RHT-INT8-compressed Gated DeltaNet recurrent states in `0600` `O_EXCL` atomic files
/// protected by a trailing SHA-256 integrity digest under a bounded LRU disk budget.
public final class SSDPrefixCacheStore: Sendable {
    /// Complete serializable snapshot of one prefix's attention KV and optional hybrid recurrent state.
    public struct SnapshotPayload: Sendable, Equatable {
        public let modelFingerprint: String
        public let tokens: [Int]
        public let layerCount: Int
        public let keyValueHeadCount: Int
        public let headDimension: Int
        public let storageName: String
        public let layerLengths: [Int]
        public let keyPlaneBytes: Data
        public let valuePlaneBytes: Data
        public let recurrentConsumed: Int?
        public let recurrentConvolutionBytes: Data?
        public let recurrentDeltaRHT8Bytes: Data?

        public init(
            modelFingerprint: String,
            tokens: [Int],
            layerCount: Int,
            keyValueHeadCount: Int,
            headDimension: Int,
            storageName: String,
            layerLengths: [Int],
            keyPlaneBytes: Data,
            valuePlaneBytes: Data,
            recurrentConsumed: Int? = nil,
            recurrentConvolutionBytes: Data? = nil,
            recurrentDeltaRHT8Bytes: Data? = nil
        ) {
            self.modelFingerprint = modelFingerprint
            self.tokens = tokens
            self.layerCount = layerCount
            self.keyValueHeadCount = keyValueHeadCount
            self.headDimension = headDimension
            self.storageName = storageName
            self.layerLengths = layerLengths
            self.keyPlaneBytes = keyPlaneBytes
            self.valuePlaneBytes = valuePlaneBytes
            self.recurrentConsumed = recurrentConsumed
            self.recurrentConvolutionBytes = recurrentConvolutionBytes
            self.recurrentDeltaRHT8Bytes = recurrentDeltaRHT8Bytes
        }
    }

    /// Snapshot magic header (`BSKV`) and `BSKV v2` format version (adds trailing 32-byte SHA-256 digest).
    public static let magic: [UInt8] = [0x42, 0x53, 0x4B, 0x56]
    public static let formatVersion: UInt32 = 2

    public let directory: URL
    public let maxBytes: Int64
    private let lock = Lock<Void>(())

    public init(directory: URL, maxBytes: Int64 = 4 * 1024 * 1024 * 1024) throws(EngineError) {
        self.directory = directory
        self.maxBytes = Swift.max(maxBytes, 1024 * 1024)
        do {
            try FileManager.default.createDirectory(
                at: directory,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700])
            _ = unsafe chmod(directory.path, 0o700)
        } catch {
            throw EngineError.malformedField(
                "cannot create SSD prefix cache directory \(directory.path): \(error)")
        }
    }

    /// Collision-resistant SHA-256 key (`32` hex chars = `128` bits) over `(modelFingerprint, tokens)`.
    public static func cacheKey(modelFingerprint: String, tokens: [Int]) -> String {
        var input = Data()
        input.reserveCapacity(modelFingerprint.utf8.count + 8 + tokens.count * 8)
        input.append(contentsOf: modelFingerprint.utf8)
        input.append(0xFF)
        for t in tokens { RHTStateCodec.appendUInt64(&input, UInt64(bitPattern: Int64(t))) }
        return SSDPrefixSHA256.hexKey(input, prefixBytes: 16)
    }

    /// Writes `payload` atomically (`O_CREAT | O_EXCL | O_NOFOLLOW`, mode `0600`) and evicts LRU entries
    /// past `maxBytes`.
    public func save(_ payload: SnapshotPayload) throws(EngineError) {
        guard !payload.tokens.isEmpty else { return }
        let encoded = Self.encodeSnapshot(payload)
        let key = Self.cacheKey(modelFingerprint: payload.modelFingerprint, tokens: payload.tokens)
        let finalURL = directory.appendingPathComponent("\(key).bskv")
        try lock.withLock { (_) throws(EngineError) in
            let tmpURL = directory.appendingPathComponent(".\(key).\(UUID().uuidString).tmp")
            try Self.writePrivateAtomic(encoded, tempURL: tmpURL, finalURL: finalURL)
            evictIfNeededLocked()
        }
    }

    /// Loads and integrity-verifies the exact `BSKV v2` snapshot for `(modelFingerprint, tokens)`.
    /// Rejects and removes any truncated or SHA-256-tampered file, returning `nil`.
    public func load(modelFingerprint: String, tokens: [Int]) -> SnapshotPayload? {
        guard !tokens.isEmpty else { return nil }
        let key = Self.cacheKey(modelFingerprint: modelFingerprint, tokens: tokens)
        let url = directory.appendingPathComponent("\(key).bskv")
        return lock.withLock { _ in
            guard let data = try? Data(contentsOf: url) else { return nil }
            guard let decoded = try? Self.decodeSnapshot(data),
                decoded.modelFingerprint == modelFingerprint,
                decoded.tokens == tokens
            else {
                try? FileManager.default.removeItem(at: url)
                return nil
            }
            try? FileManager.default.setAttributes(
                [.modificationDate: Date()], ofItemAtPath: url.path)
            return decoded
        }
    }

    /// Finds the longest cached boundary in `candidateLengths` matching a prefix of `prompt`.
    public func loadLongestBoundary(
        modelFingerprint: String, prompt: [Int], candidateLengths: [Int]
    ) -> SnapshotPayload? {
        let sorted = candidateLengths.filter { $0 > 0 && $0 < prompt.count }.sorted(by: >)
        for length in sorted {
            let prefix = Array(prompt.prefix(length))
            if let hit = load(modelFingerprint: modelFingerprint, tokens: prefix) {
                return hit
            }
        }
        return nil
    }

    public struct Stats: Sendable, Equatable {
        public let entryCount: Int
        public let totalBytes: Int64
    }

    public func stats() -> Stats {
        lock.withLock { _ in
            let files = listCacheFilesLocked()
            let total = files.reduce(Int64(0)) { $0 + $1.size }
            return Stats(entryCount: files.count, totalBytes: total)
        }
    }

    public func currentDiskBytes() -> Int64 {
        lock.withLock { _ in listCacheFilesLocked().reduce(0) { $0 + $1.size } }
    }

    public func clear() {
        lock.withLock { _ in
            for item in listCacheFilesLocked() {
                try? FileManager.default.removeItem(at: item.url)
            }
        }
    }

    private struct CacheFile {
        let url: URL
        let size: Int64
        let mtime: Date
    }

    private func listCacheFilesLocked() -> [CacheFile] {
        guard
            let urls = try? FileManager.default.contentsOfDirectory(
                at: directory,
                includingPropertiesForKeys: [.fileSizeKey, .contentModificationDateKey],
                options: .skipsHiddenFiles)
        else { return [] }
        return urls.compactMap { url in
            guard url.pathExtension == "bskv",
                let vals = try? url.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey]),
                let size = vals.fileSize
            else { return nil }
            return CacheFile(
                url: url, size: Int64(size), mtime: vals.contentModificationDate ?? .distantPast)
        }
    }

    private func evictIfNeededLocked() {
        var files = listCacheFilesLocked()
        var total = files.reduce(Int64(0)) { $0 + $1.size }
        guard total > maxBytes else { return }
        files.sort { $0.mtime < $1.mtime }
        for file in files where total > maxBytes {
            try? FileManager.default.removeItem(at: file.url)
            total -= file.size
        }
    }
}

// MARK: - BSKV v2 Binary Wire Codec & Atomic 0600 IO

extension SSDPrefixCacheStore {
    public static func encodeSnapshot(_ payload: SnapshotPayload) -> Data {
        var out = Data()
        out.reserveCapacity(
            256 + payload.tokens.count * 4 + payload.keyPlaneBytes.count
                + payload.valuePlaneBytes.count + SSDPrefixSHA256.digestByteCount)
        out.append(contentsOf: magic)
        appendUInt32(&out, formatVersion)
        appendString(&out, payload.modelFingerprint)
        appendString(&out, payload.storageName)
        appendUInt32(&out, UInt32(payload.layerCount))
        appendUInt32(&out, UInt32(payload.keyValueHeadCount))
        appendUInt32(&out, UInt32(payload.headDimension))
        appendUInt32(&out, UInt32(payload.tokens.count))
        for t in payload.tokens { appendUInt32(&out, UInt32(bitPattern: Int32(t))) }
        appendUInt32(&out, UInt32(payload.layerLengths.count))
        for len in payload.layerLengths { appendUInt32(&out, UInt32(len)) }
        appendBlob(&out, payload.keyPlaneBytes)
        appendBlob(&out, payload.valuePlaneBytes)
        let hasRecurrent: UInt32 =
            (payload.recurrentConsumed != nil && payload.recurrentConvolutionBytes != nil
                && payload.recurrentDeltaRHT8Bytes != nil) ? 1 : 0
        appendUInt32(&out, hasRecurrent)
        if hasRecurrent == 1 {
            appendUInt32(&out, UInt32(payload.recurrentConsumed ?? 0))
            appendBlob(&out, payload.recurrentConvolutionBytes ?? Data())
            appendBlob(&out, payload.recurrentDeltaRHT8Bytes ?? Data())
        }
        let mac = SSDPrefixSHA256.digest(out)
        out.append(contentsOf: mac)
        return out
    }

    public static func decodeSnapshot(_ data: Data) throws(EngineError) -> SnapshotPayload {
        let minLen = 8 + SSDPrefixSHA256.digestByteCount
        guard data.count >= minLen else {
            throw EngineError.malformedField("SSD snapshot too short")
        }
        guard Array(data.prefix(4)) == magic else {
            throw EngineError.malformedField("SSD snapshot bad magic")
        }
        let bodyEnd = data.count - SSDPrefixSHA256.digestByteCount
        let body = data.subdata(in: 0 ..< bodyEnd)
        let expectedMAC = Array(data[bodyEnd ..< data.count])
        let actualMAC = SSDPrefixSHA256.digest(body)
        guard SSDPrefixSHA256.constantTimeEqual(actualMAC, expectedMAC) else {
            throw EngineError.malformedField("SSD prefix snapshot SHA-256 integrity mismatch")
        }
        var c = 4
        let version = try readUInt32(body, &c)
        guard version == formatVersion else {
            throw EngineError.malformedField("unsupported SSD snapshot version \(version)")
        }
        let fingerprint = try readString(body, &c)
        let storageName = try readString(body, &c)
        let layerCount = Int(try readUInt32(body, &c))
        let kvHeads = Int(try readUInt32(body, &c))
        let headDim = Int(try readUInt32(body, &c))
        let tokCount = Int(try readUInt32(body, &c))
        guard tokCount > 0, tokCount <= 1_048_576, layerCount > 0, kvHeads > 0, headDim > 0 else {
            throw EngineError.malformedField("SSD snapshot invalid geometry")
        }
        var tokens: [Int] = []
        tokens.reserveCapacity(tokCount)
        for _ in 0 ..< tokCount { tokens.append(Int(Int32(bitPattern: try readUInt32(body, &c)))) }
        let lenCount = Int(try readUInt32(body, &c))
        guard lenCount == layerCount else {
            throw EngineError.malformedField("SSD snapshot layerLengths count mismatch")
        }
        var layerLengths: [Int] = []
        layerLengths.reserveCapacity(lenCount)
        for _ in 0 ..< lenCount { layerLengths.append(Int(try readUInt32(body, &c))) }
        let keyBytes = try readBlob(body, &c)
        let valBytes = try readBlob(body, &c)
        let hasRec = try readUInt32(body, &c)
        var recConsumed: Int?
        var recConv: Data?
        var recDelta: Data?
        if hasRec == 1 {
            recConsumed = Int(try readUInt32(body, &c))
            recConv = try readBlob(body, &c)
            recDelta = try readBlob(body, &c)
        }
        guard c == body.count else {
            throw EngineError.malformedField("SSD snapshot trailing unparsed bytes")
        }
        return SnapshotPayload(
            modelFingerprint: fingerprint, tokens: tokens, layerCount: layerCount,
            keyValueHeadCount: kvHeads, headDimension: headDim, storageName: storageName,
            layerLengths: layerLengths, keyPlaneBytes: keyBytes, valuePlaneBytes: valBytes,
            recurrentConsumed: recConsumed, recurrentConvolutionBytes: recConv,
            recurrentDeltaRHT8Bytes: recDelta)
    }

    // MARK: - Private Atomic `0600` File IO & LRU Eviction

    private static func writePrivateAtomic(
        _ data: Data, tempURL: URL, finalURL: URL
    ) throws(EngineError) {
        let flags = O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW
        let fd = unsafe open(tempURL.path, flags, mode_t(0o600))
        guard fd >= 0 else {
            throw EngineError.malformedField(
                "failed to create private SSD snapshot temp file \(tempURL.path): errno \(errno)")
        }
        var succeeded = false
        defer {
            _ = close(fd)
            if !succeeded { _ = unsafe unlink(tempURL.path) }
        }
        _ = fchmod(fd, mode_t(0o600))
        let bytes = [UInt8](data)
        let wroteAll: Bool = bytes.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return bytes.isEmpty }
            var offset = 0
            while offset < bytes.count {
                let written = unsafe write(fd, base.advanced(by: offset), bytes.count - offset)
                if written < 0 {
                    if errno == EINTR { continue }
                    return false
                }
                if written == 0 { return false }
                offset += written
            }
            return true
        }
        guard wroteAll else {
            throw EngineError.malformedField("short write to SSD snapshot \(tempURL.path)")
        }
        guard unsafe rename(tempURL.path, finalURL.path) == 0 else {
            throw EngineError.malformedField(
                "failed to rename SSD snapshot into \(finalURL.path): errno \(errno)")
        }
        succeeded = true
    }

    private static func appendUInt32(_ d: inout Data, _ v: UInt32) {
        RHTStateCodec.appendUInt32(&d, v)
    }

    private static func appendString(_ d: inout Data, _ s: String) {
        let bytes = Array(s.utf8)
        RHTStateCodec.appendUInt32(&d, UInt32(bytes.count))
        d.append(contentsOf: bytes)
    }

    private static func appendBlob(_ d: inout Data, _ blob: Data) {
        RHTStateCodec.appendUInt64(&d, UInt64(blob.count))
        d.append(blob)
    }

    private static func readUInt32(_ d: Data, _ c: inout Int) throws(EngineError) -> UInt32 {
        guard c + 4 <= d.count else { throw EngineError.malformedField("truncated uint32") }
        let v = RHTStateCodec.readUInt32(d, at: c)
        c += 4
        return v
    }

    private static func readUInt64(_ d: Data, _ c: inout Int) throws(EngineError) -> UInt64 {
        guard c + 8 <= d.count else { throw EngineError.malformedField("truncated uint64") }
        let v = RHTStateCodec.readUInt64(d, at: c)
        c += 8
        return v
    }

    private static func readString(_ d: Data, _ c: inout Int) throws(EngineError) -> String {
        let len = Int(try readUInt32(d, &c))
        guard c + len <= d.count else { throw EngineError.malformedField("truncated string") }
        let s = String(decoding: d[c ..< (c + len)], as: UTF8.self)
        c += len
        return s
    }

    private static func readBlob(_ d: Data, _ c: inout Int) throws(EngineError) -> Data {
        let len = Int(try readUInt64(d, &c))
        guard c + len <= d.count else { throw EngineError.malformedField("truncated blob") }
        let slice = d.subdata(in: c ..< (c + len))
        c += len
        return slice
    }
}
