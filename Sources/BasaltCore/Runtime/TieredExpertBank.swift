import AemiKernel
public import Foundation

#if canImport(Darwin)
    import Darwin
#elseif canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

/// Bounded LRU expert bank backed by `F_NOCACHE` direct-I/O `pread` for sparse Mixture-of-Experts models whose
/// full expert weights exceed physical RAM.
///
/// Cold experts are read straight from SSD via a `fcntl(fd, F_NOCACHE, 1)` descriptor so streaming tens of gigabytes
/// of inactive experts never pollutes macOS's unified buffer cache or pushes KV/app pages into swap. Hot experts stay
/// resident up to `budgetBytes`, evicted least-recently-used, and can be trimmed dynamically under OS memory pressure.
public final class TieredExpertBank: Sendable {
    public struct ExpertKey: Hashable, Sendable {
        public let layer: Int
        public let expert: Int

        public init(layer: Int, expert: Int) {
            self.layer = layer
            self.expert = expert
        }
    }

    /// On-disk byte location and tensor metadata for one expert's `(gate, up, down)` triplet,
    /// supporting single-file and multi-shard checkpoints via per-tensor shard indices.
    public struct ExpertLocation: Sendable {
        public let gate: TensorDescriptor
        public let up: TensorDescriptor
        public let down: TensorDescriptor
        public let baseOffset: Int
        public let gateShard: Int
        public let upShard: Int
        public let downShard: Int

        public init(
            gate: TensorDescriptor,
            up: TensorDescriptor,
            down: TensorDescriptor,
            baseOffset: Int = 0,
            gateShard: Int = 0,
            upShard: Int = 0,
            downShard: Int = 0
        ) {
            self.gate = gate
            self.up = up
            self.down = down
            self.baseOffset = baseOffset
            self.gateShard = gateShard
            self.upShard = upShard
            self.downShard = downShard
        }

        public var totalBytes: Int { gate.byteCount + up.byteCount + down.byteCount }
    }

    public struct Stats: Sendable, Equatable {
        public let hits: Int
        public let misses: Int
        public let evictions: Int
        public let bytesStreamedFromDisk: Int
        public let residentBytes: Int
        public let residentExperts: Int
        public let budgetBytes: Int
    }

    private struct CacheEntry: Sendable {
        let weights: QwenMoEFeedForward.ExpertWeights
        let byteCount: Int
        var lastUsed: UInt64
    }

    private struct State: Sendable {
        var budgetBytes: Int
        var entries: [ExpertKey: CacheEntry] = [:]
        var residentBytes = 0
        var tick: UInt64 = 0
        var hits = 0
        var misses = 0
        var evictions = 0
        var bytesStreamedFromDisk = 0
    }

    private struct ShardHandle: Sendable {
        let path: String
        let fd: Int32
        let byteCount: Int
    }

    public let path: String
    public let fileByteCount: Int
    private let shards: [ShardHandle]
    let locations: [ExpertKey: ExpertLocation]
    private let state: Lock<State>
    let prefetchState = Lock(PrefetchState())

    /// Opens `url` read-only with `O_CLOEXEC` and `F_NOCACHE` (bypassing macOS's unified file cache).
    public convenience init(
        url: URL,
        locations: [ExpertKey: ExpertLocation],
        budgetBytes: Int
    ) throws(EngineError) {
        try self.init(urls: [url], locations: locations, budgetBytes: budgetBytes)
    }

    /// Opens one or more shard files read-only with `O_CLOEXEC` and `F_NOCACHE` (supporting multi-shard GGUF & MLX MoE).
    public init(
        urls: [URL],
        locations: [ExpertKey: ExpertLocation],
        budgetBytes: Int
    ) throws(EngineError) {
        guard let first = urls.first else {
            throw EngineError.malformedField("TieredExpertBank requires at least one backing shard file")
        }
        var opened: [ShardHandle] = []
        opened.reserveCapacity(urls.count)
        var totalBytes = 0
        for shardURL in urls {
            let descriptor = unsafe open(shardURL.path, O_RDONLY | O_CLOEXEC)
            guard descriptor >= 0 else {
                let err = errno
                for handle in opened { close(handle.fd) }
                throw EngineError.unreadableFile(path: shardURL.path, errno: err)
            }
            var st = stat()
            guard unsafe fstat(descriptor, &st) == 0 else {
                let err = errno
                close(descriptor)
                for handle in opened { close(handle.fd) }
                throw EngineError.unreadableFile(path: shardURL.path, errno: err)
            }
            #if canImport(Darwin)
                _ = fcntl(descriptor, F_NOCACHE, 1)
            #endif
            let size = Int(st.st_size)
            totalBytes += size
            opened.append(ShardHandle(path: shardURL.path, fd: descriptor, byteCount: size))
        }
        self.path = first.path
        self.fileByteCount = totalBytes
        self.shards = opened
        self.locations = locations
        self.state = Lock(State(budgetBytes: Swift.max(0, budgetBytes)))
    }

    deinit {
        for handle in shards { close(handle.fd) }
    }

    /// Returns the `(gate, up, down)` weight views for `(layer, expert)`, serving from the hot LRU bank on hit
    /// or streaming directly from disk via `pread` on miss.
    public func expert(layer: Int, index: Int) throws(EngineError) -> QwenMoEFeedForward.ExpertWeights {
        let key = ExpertKey(layer: layer, expert: index)
        if let hit = lookup(key) { return hit }
        guard let location = locations[key] else {
            throw EngineError.missingTensor(name: "blk.\(layer).expert.\(index)")
        }
        let weights = try readExpertFromDisk(location)
        insert(weights, for: key, bytes: location.totalBytes)
        return weights
    }

    /// Warms `experts` for `layer` into the hot LRU bank (for overlapping next-layer I/O with current-layer compute).
    public func prefetch(layer: Int, experts: [Int]) {
        for index in experts {
            let key = ExpertKey(layer: layer, expert: index)
            if lookup(key) != nil { continue }
            guard let location = locations[key],
                let weights = try? readExpertFromDisk(location)
            else { continue }
            insert(weights, for: key, bytes: location.totalBytes)
        }
    }

    /// Shrinks the resident LRU bank to fit `newBudgetBytes` (e.g., on macOS memory pressure), returning evicted count.
    @discardableResult
    public func trim(toBudgetBytes newBudgetBytes: Int) -> Int {
        state.withLock { s in
            s.budgetBytes = Swift.max(0, newBudgetBytes)
            return Self.evictUntilWithinBudget(&s)
        }
    }

    public func stats() -> Stats {
        state.withLock { s in
            Stats(
                hits: s.hits, misses: s.misses, evictions: s.evictions,
                bytesStreamedFromDisk: s.bytesStreamedFromDisk,
                residentBytes: s.residentBytes, residentExperts: s.entries.count,
                budgetBytes: s.budgetBytes)
        }
    }

    private func lookup(_ key: ExpertKey) -> QwenMoEFeedForward.ExpertWeights? {
        state.withLock { s in
            guard var entry = s.entries[key] else { return nil }
            s.tick &+= 1
            entry.lastUsed = s.tick
            s.entries[key] = entry
            s.hits += 1
            return entry.weights
        }
    }

    private func insert(_ weights: QwenMoEFeedForward.ExpertWeights, for key: ExpertKey, bytes: Int) {
        state.withLock { s in
            s.misses += 1
            s.bytesStreamedFromDisk += bytes
            guard s.budgetBytes > 0, bytes <= s.budgetBytes else { return }
            if let existing = s.entries.removeValue(forKey: key) {
                s.residentBytes -= existing.byteCount
            }
            s.tick &+= 1
            s.entries[key] = CacheEntry(weights: weights, byteCount: bytes, lastUsed: s.tick)
            s.residentBytes += bytes
            _ = Self.evictUntilWithinBudget(&s)
        }
    }

    @discardableResult
    private static func evictUntilWithinBudget(_ s: inout State) -> Int {
        var evicted = 0
        while s.residentBytes > s.budgetBytes,
            let victim = s.entries.min(by: { $0.value.lastUsed < $1.value.lastUsed })?.key,
            let removed = s.entries.removeValue(forKey: victim)
        {
            s.residentBytes -= removed.byteCount
            s.evictions += 1
            evicted += 1
        }
        return evicted
    }

    func isResident(_ key: ExpertKey) -> Bool {
        state.withLock { $0.entries[key] != nil }
    }

    func currentBudgetBytes() -> Int {
        state.withLock { $0.budgetBytes }
    }

    func insertPrefetched(_ weights: QwenMoEFeedForward.ExpertWeights, for key: ExpertKey, bytes: Int) {
        state.withLock { s in
            guard s.budgetBytes > 0, bytes <= s.budgetBytes else { return }
            guard s.entries[key] == nil else { return }
            s.bytesStreamedFromDisk += bytes
            s.tick &+= 1
            s.entries[key] = CacheEntry(weights: weights, byteCount: bytes, lastUsed: s.tick)
            s.residentBytes += bytes
            _ = Self.evictUntilWithinBudget(&s)
        }
    }

    func readExpertFromDisk(
        _ location: ExpertLocation
    ) throws(EngineError) -> QwenMoEFeedForward.ExpertWeights {
        let gate = try readTensor(location.gate, baseOffset: location.baseOffset, shardIndex: location.gateShard)
        let up = try readTensor(location.up, baseOffset: location.baseOffset, shardIndex: location.upShard)
        let down = try readTensor(location.down, baseOffset: location.baseOffset, shardIndex: location.downShard)
        return QwenMoEFeedForward.ExpertWeights(gate: gate, up: up, down: down)
    }

    private func readTensor(
        _ descriptor: TensorDescriptor, baseOffset: Int, shardIndex: Int
    ) throws(EngineError) -> TensorView {
        guard shards.indices.contains(shardIndex) else {
            throw EngineError.malformedField("expert shard index \(shardIndex) out of bounds (\(shards.count))")
        }
        let shard = shards[shardIndex]
        let (fileOffset, overflow1) = baseOffset.addingReportingOverflow(descriptor.dataOffset)
        let (endOffset, overflow2) = fileOffset.addingReportingOverflow(descriptor.byteCount)
        guard !overflow1, !overflow2, fileOffset >= 0, endOffset <= shard.byteCount else {
            throw EngineError.truncatedFile(
                path: shard.path, needed: endOffset, available: shard.byteCount)
        }
        var data = Data(count: descriptor.byteCount)
        var remaining = descriptor.byteCount
        var cursor = 0
        while remaining > 0 {
            let chunkRead: Int = unsafe data.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return -1 }
                // SAFETY: `cursor + remaining == descriptor.byteCount == raw.count`, bounds verified above.
                return unsafe pread(shard.fd, base.advanced(by: cursor), remaining, off_t(fileOffset + cursor))
            }
            if chunkRead < 0 {
                if errno == EINTR { continue }
                throw EngineError.unreadableFile(path: shard.path, errno: errno)
            }
            if chunkRead == 0 {
                throw EngineError.truncatedFile(path: shard.path, needed: endOffset, available: fileOffset + cursor)
            }
            cursor += chunkRead
            remaining -= chunkRead
        }
        return try TensorView(descriptor: descriptor, bytes: data)
    }
}
