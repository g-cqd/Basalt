public import Foundation
import Synchronization

/// Content-addressed Cold-SSD KV-cache & Hybrid Boundary Snapshot Store (inspired by `oMLX`'s
/// `paged_ssd_cache.py` + `boundary_snapshot_store.py` and `Splash`'s `CacheDirectory`).
///
/// Persists prefix KV-cache snapshots (exact F16/F32 or raw KIVI planes) **and** hybrid Gated DeltaNet
/// recurrent boundary snapshots (compressed ~4× via `RHTStateCodec` RHT-INT8 for delta matrices +
/// exact FP32 convolution history) to disk under a deterministic FNV-1a-128 content hash of
/// `(modelFingerprint, tokenPrefix)`.
///
/// Key properties:
/// - **Survives server restarts and RAM slot evictions** with instant NVMe restore (~3–7 GB/s) instead of
///   re-prefilling 10k–100k token coding-agent prompts.
/// - **Works for BOTH pure-attention models AND hybrid linear-attention models** (Qwen3.5 / Ornith) by
///   saving boundary snapshots at prompt boundaries (system prompt, tool definitions, end of turn).
/// - **Automatic disk budget enforcement** via LRU file eviction (`maxBytes`, default 8 GiB).
/// - **Atomic writes** (`.tmp` → rename) so a crash never leaves a half-written cache entry.
public final class SSDPrefixCacheStore: Sendable {
    public struct SnapshotPayload: Sendable, Equatable {
        public struct Geometry: Sendable, Equatable {
            public let layerCount: Int
            public let keyValueHeadCount: Int
            public let headDimension: Int
            public let storageName: String
            public let layerLengths: [Int]
        }

        public struct Planes: Sendable, Equatable {
            public let keyBytes: Data
            public let valueBytes: Data
            public let recurrentConsumed: Int?
            public let recurrentConvolutionBytes: Data?
            public let recurrentDeltaRHT8Bytes: Data?
        }

        public let modelFingerprint: String
        public let tokens: [Int]
        public let geometry: Geometry
        public let planes: Planes

        public var layerCount: Int { geometry.layerCount }
        public var keyValueHeadCount: Int { geometry.keyValueHeadCount }
        public var headDimension: Int { geometry.headDimension }
        public var storageName: String { geometry.storageName }
        public var layerLengths: [Int] { geometry.layerLengths }
        public var keyPlaneBytes: Data { planes.keyBytes }
        public var valuePlaneBytes: Data { planes.valueBytes }
        public var recurrentConsumed: Int? { planes.recurrentConsumed }
        public var recurrentConvolutionBytes: Data? { planes.recurrentConvolutionBytes }
        public var recurrentDeltaRHT8Bytes: Data? { planes.recurrentDeltaRHT8Bytes }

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
            self.geometry = Geometry(
                layerCount: layerCount, keyValueHeadCount: keyValueHeadCount,
                headDimension: headDimension, storageName: storageName, layerLengths: layerLengths)
            self.planes = Planes(
                keyBytes: keyPlaneBytes, valueBytes: valuePlaneBytes,
                recurrentConsumed: recurrentConsumed,
                recurrentConvolutionBytes: recurrentConvolutionBytes,
                recurrentDeltaRHT8Bytes: recurrentDeltaRHT8Bytes)
        }
    }

    public struct Stats: Sendable, Equatable {
        public let entryCount: Int
        public let totalBytes: Int64
    }

    public let directory: URL
    public let maxBytes: Int64
    private let lock = Mutex<Void>(())

    public init(directory: URL, maxBytes: Int64 = 8 * 1024 * 1024 * 1024) throws {
        self.directory = directory
        self.maxBytes = Swift.max(maxBytes, 1024 * 1024)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    /// Deterministic 128-bit hex key for `(modelFingerprint, tokens)` using dual FNV-1a hashes.
    public static func contentKey(modelFingerprint: String, tokens: [Int]) -> String {
        var h1: UInt64 = 0xcbf2_9ce4_8422_2325
        var h2: UInt64 = 0x8422_2325_cbf2_9ce4
        let prime1: UInt64 = 0x0000_0100_0000_01B3
        let prime2: UInt64 = 0x0000_0100_0000_01B5
        for b in modelFingerprint.utf8 {
            h1 ^= UInt64(b)
            h1 &*= prime1
            h2 ^= UInt64(b)
            h2 &*= prime2
        }
        h1 ^= 0xFF
        h1 &*= prime1
        for tok in tokens {
            let u = UInt64(bitPattern: Int64(tok))
            h1 ^= u
            h1 &*= prime1
            h2 ^= (u &* 0x9E37_79B9_7F4A_7C15)
            h2 &*= prime2
        }
        return hex64(h1) + hex64(h2)
    }

    private static func hex64(_ value: UInt64) -> String {
        let s = String(value, radix: 16, uppercase: false)
        return s.count < 16 ? String(repeating: "0", count: 16 - s.count) + s : s
    }

    /// Persists `snapshot` atomically under its content-addressed key and enforces `maxBytes` via LRU eviction.
    public func save(_ snapshot: SnapshotPayload) throws {
        let key = Self.contentKey(
            modelFingerprint: snapshot.modelFingerprint, tokens: snapshot.tokens)
        let encoded = Self.encode(snapshot)
        let dest = directory.appendingPathComponent("\(key).bskv")
        let tmp = directory.appendingPathComponent("\(key).\(UUID().uuidString).tmp")
        try lock.withLock { _ in
            try encoded.write(to: tmp, options: .atomic)
            if FileManager.default.fileExists(atPath: dest.path) {
                try FileManager.default.removeItem(at: dest)
            }
            try FileManager.default.moveItem(at: tmp, to: dest)
            evictIfNeededLocked()
        }
    }

    /// Loads an exact prefix match if present on SSD, updating its modification time for LRU accounting.
    public func load(modelFingerprint: String, tokens: [Int]) -> SnapshotPayload? {
        let key = Self.contentKey(modelFingerprint: modelFingerprint, tokens: tokens)
        let url = directory.appendingPathComponent("\(key).bskv")
        return lock.withLock { _ in
            guard FileManager.default.fileExists(atPath: url.path),
                let data = try? Data(contentsOf: url),
                let payload = try? Self.decode(data),
                payload.modelFingerprint == modelFingerprint,
                payload.tokens == tokens
            else { return nil }
            try? FileManager.default.setAttributes(
                [.modificationDate: Date()], ofItemAtPath: url.path)
            return payload
        }
    }

    /// Searches for the longest persisted prefix boundary of `prompt` (strictly shorter than `prompt.count`
    /// so the final token still produces fresh logits) at the given candidate lengths (longest first).
    public func loadLongestBoundary(
        modelFingerprint: String, prompt: [Int], candidateLengths: [Int]
    ) -> SnapshotPayload? {
        let sorted = Set(candidateLengths.filter { $0 > 0 && $0 < prompt.count }).sorted(by: >)
        for length in sorted {
            if let hit = load(modelFingerprint: modelFingerprint, tokens: Array(prompt.prefix(length))) {
                return hit
            }
        }
        return nil
    }

    public func stats() -> Stats {
        lock.withLock { _ in
            let files = listCacheFilesLocked()
            let total = files.reduce(Int64(0)) { $0 + $1.size }
            return Stats(entryCount: files.count, totalBytes: total)
        }
    }

    // MARK: - Binary Wire Format (`BSKV` v1)

    static func encode(_ p: SnapshotPayload) -> Data {
        var out = Data()
        out.append(contentsOf: "BSKV".utf8)
        appendUInt32(&out, 1)  // version
        appendString(&out, p.modelFingerprint)
        appendString(&out, p.storageName)
        appendUInt32(&out, UInt32(p.layerCount))
        appendUInt32(&out, UInt32(p.keyValueHeadCount))
        appendUInt32(&out, UInt32(p.headDimension))
        appendUInt32(&out, UInt32(p.tokens.count))
        for tok in p.tokens { appendUInt32(&out, UInt32(bitPattern: Int32(tok))) }
        appendUInt32(&out, UInt32(p.layerLengths.count))
        for len in p.layerLengths { appendUInt32(&out, UInt32(len)) }
        appendBlob(&out, p.keyPlaneBytes)
        appendBlob(&out, p.valuePlaneBytes)
        let hasRecurrent: UInt8 = p.recurrentConsumed != nil ? 1 : 0
        out.append(hasRecurrent)
        if let consumed = p.recurrentConsumed {
            appendUInt32(&out, UInt32(consumed))
            appendBlob(&out, p.recurrentConvolutionBytes ?? Data())
            appendBlob(&out, p.recurrentDeltaRHT8Bytes ?? Data())
        }
        return out
    }

    static func decode(_ data: Data) throws(EngineError) -> SnapshotPayload {
        try RHTStateCodec.validateMagic(data, minimumBytes: 8, magic: "BSKV", label: "BSKV")
        var cursor = 4
        let version = try readUInt32(data, &cursor)
        guard version == 1 else {
            throw EngineError.malformedField("unsupported BSKV version \(version)")
        }
        let fingerprint = try readString(data, &cursor)
        let storageName = try readString(data, &cursor)
        let layerCount = Int(try readUInt32(data, &cursor))
        let kvHeads = Int(try readUInt32(data, &cursor))
        let headDim = Int(try readUInt32(data, &cursor))
        let tokCount = Int(try readUInt32(data, &cursor))
        var tokens: [Int] = []
        tokens.reserveCapacity(tokCount)
        for _ in 0 ..< tokCount {
            tokens.append(Int(Int32(bitPattern: try readUInt32(data, &cursor))))
        }
        let lenCount = Int(try readUInt32(data, &cursor))
        var layerLengths: [Int] = []
        layerLengths.reserveCapacity(lenCount)
        for _ in 0 ..< lenCount {
            layerLengths.append(Int(try readUInt32(data, &cursor)))
        }
        let keyBytes = try readBlob(data, &cursor)
        let valBytes = try readBlob(data, &cursor)
        guard cursor < data.count else { throw EngineError.malformedField("truncated BSKV flag") }
        let hasRecurrent = data[cursor] != 0
        cursor += 1
        var recConsumed: Int?
        var recConv: Data?
        var recDelta: Data?
        if hasRecurrent {
            recConsumed = Int(try readUInt32(data, &cursor))
            recConv = try readBlob(data, &cursor)
            recDelta = try readBlob(data, &cursor)
        }
        return SnapshotPayload(
            modelFingerprint: fingerprint, tokens: tokens, layerCount: layerCount,
            keyValueHeadCount: kvHeads, headDimension: headDim, storageName: storageName,
            layerLengths: layerLengths, keyPlaneBytes: keyBytes, valuePlaneBytes: valBytes,
            recurrentConsumed: recConsumed, recurrentConvolutionBytes: recConv,
            recurrentDeltaRHT8Bytes: recDelta)
    }

    // MARK: - LRU Eviction & Binary Primitives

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

    private static func appendUInt32(_ d: inout Data, _ v: UInt32) {
        RHTStateCodec.appendUInt32(&d, v)
    }

    private static func appendUInt64(_ d: inout Data, _ v: UInt64) {
        RHTStateCodec.appendUInt64(&d, v)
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
