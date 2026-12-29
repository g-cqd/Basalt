#if canImport(CoreML) && canImport(CoreVideo) && canImport(IOSurface) && canImport(Metal)
    import CoreML
    internal import CryptoKit
    public import Foundation

    /// Content-addressed persistent `.mlmodelc` disk cache (`~/.cache/basalt/coreml/` by default,
    /// `0700` directory permissions, atomic move-into-place, bounded LRU eviction, and disk-space
    /// preflight guard).
    ///
    /// Eliminates repeated `ANECompilerService` cold compiles across launches, mitigating both
    /// multi-second startup latency and the root-owned `ANECompilerService` unlinked `.bc.mlir`
    /// disk-exhaustion bug documented on macOS 27.
    public struct CoreMLModelCache: Sendable {
        /// Default total disk budget for cached `.mlmodelc` bundles (2 GiB).
        public static let defaultMaxCacheBytes: Int64 = 2 << 30
        /// Minimum free disk headroom required before triggering a cold `MLModel.compileModel` (4 GiB floor).
        public static let minimumFreeDiskFloorBytes: Int64 = 4 << 30

        public let cacheDirectory: URL
        public let maxCacheBytes: Int64

        public init(
            cacheDirectory: URL? = nil,
            maxCacheBytes: Int64 = CoreMLModelCache.defaultMaxCacheBytes
        ) {
            self.cacheDirectory = cacheDirectory ?? Self.defaultCacheDirectory()
            self.maxCacheBytes = Swift.max(1 << 20, maxCacheBytes)
        }

        /// Default persistent cache root: `~/.cache/basalt/coreml/` (falls back to `Library/Caches`).
        public static func defaultCacheDirectory() -> URL {
            let home = FileManager.default.homeDirectoryForCurrentUser
            if !home.path.isEmpty {
                return
                    home
                    .appendingPathComponent(".cache", isDirectory: true)
                    .appendingPathComponent("basalt", isDirectory: true)
                    .appendingPathComponent("coreml", isDirectory: true)
            }
            let base =
                FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
                ?? FileManager.default.temporaryDirectory
            return base.appendingPathComponent("dev.basalt.coreml", isDirectory: true)
        }

        /// Computes a deterministic 64-hex SHA-256 cache key binding `(chipIdentifier, osBuild,
        /// modelDigest, graphTag)` so OS upgrades or chip migrations never load stale `.mlmodelc` artifacts.
        public static func cacheKey(
            modelDigest: String,
            graphTag: String,
            chipIdentifier: String,
            osBuild: String = ProcessInfo.processInfo.operatingSystemVersionString
        ) -> String {
            var hasher = SHA256()
            for part in [chipIdentifier, "|", osBuild, "|", modelDigest, "|", graphTag] {
                hasher.update(data: Data(part.utf8))
            }
            let digest = hasher.finalize()
            let hex = Array("0123456789abcdef")
            var out = String()
            out.reserveCapacity(64)
            for byte in digest {
                out.append(hex[Int(byte >> 4)])
                out.append(hex[Int(byte & 0x0f)])
            }
            return out
        }

        /// Target `.mlmodelc` bundle URL for `key` (sanitizing to hex/alphanumeric characters only).
        public func entryURL(forKey key: String) -> URL {
            let safe = key.filter { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") }
            let name = safe.isEmpty ? "invalid" : safe
            return cacheDirectory.appendingPathComponent("\(name).mlmodelc", isDirectory: true)
        }

        /// Returns the cached `.mlmodelc` URL if present and updates its access timestamp for LRU tracking.
        public func lookup(key: String) -> URL? {
            let target = entryURL(forKey: key)
            var isDir: ObjCBool = false
            guard unsafe FileManager.default.fileExists(atPath: target.path, isDirectory: &isDir),
                isDir.boolValue
            else { return nil }
            try? FileManager.default.setAttributes(
                [.modificationDate: Date()], ofItemAtPath: target.path)
            return target
        }

        /// Ensures `cacheDirectory` exists with `0700` POSIX permissions.
        public func ensureDirectory() throws(CoreMLANEError) {
            do {
                try FileManager.default.createDirectory(
                    at: cacheDirectory,
                    withIntermediateDirectories: true,
                    attributes: [.posixPermissions: 0o700])
                try FileManager.default.setAttributes(
                    [.posixPermissions: 0o700], ofItemAtPath: cacheDirectory.path)
            } catch {
                throw .cacheDirectoryUnavailable(error.localizedDescription)
            }
        }

        /// Disk-space preflight check before triggering a cold `MLModel.compileModel` invocation.
        public func verifyDiskHeadroom(modelBytes: Int64) throws(CoreMLANEError) {
            try ensureDirectory()
            let required = Swift.max(Self.minimumFreeDiskFloorBytes, Swift.max(0, modelBytes) * 3)
            let values = try? cacheDirectory.resourceValues(
                forKeys: [.volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey])
            let available: Int64? =
                values?.volumeAvailableCapacityForImportantUsage
                ?? values?.volumeAvailableCapacity.map(Int64.init)
            if let available, available < required {
                throw .insufficientDiskSpace(availableBytes: available, requiredBytes: required)
            }
        }

        /// Atomically moves an already-compiled `.mlmodelc` bundle at `compiledTempURL` into the cache
        /// under `key`, then enforces the bounded LRU size cap.
        @discardableResult
        public func storeCompiledBundle(
            at compiledTempURL: URL,
            forKey key: String
        ) throws(CoreMLANEError) -> URL {
            try ensureDirectory()
            let fm = FileManager.default
            let destination = entryURL(forKey: key)
            let staging = cacheDirectory.appendingPathComponent(
                ".staging-\(UUID().uuidString).mlmodelc", isDirectory: true)
            do {
                try fm.moveItem(at: compiledTempURL, to: staging)
                if fm.fileExists(atPath: destination.path) {
                    _ = try fm.replaceItemAt(destination, withItemAt: staging)
                } else {
                    try fm.moveItem(at: staging, to: destination)
                }
                try? fm.setAttributes([.modificationDate: Date()], ofItemAtPath: destination.path)
            } catch {
                try? fm.removeItem(at: staging)
                throw .cacheDirectoryUnavailable("atomic store failed: \(error.localizedDescription)")
            }
            evictLRUIfNeeded(keeping: destination)
            return destination
        }

        /// Returns a cached `.mlmodelc` URL for `key`, or compiles `mlpackageURL` once via public
        /// `MLModel.compileModel(at:)` after checking disk headroom, storing the result atomically.
        public func loadOrCompile(
            key: String,
            mlpackageURL: URL,
            estimatedModelBytes: Int64 = 0
        ) async throws(CoreMLANEError) -> URL {
            if let cached = lookup(key: key) { return cached }
            try verifyDiskHeadroom(modelBytes: estimatedModelBytes)
            let compiledTemp: URL
            do {
                compiledTemp = try await MLModel.compileModel(at: mlpackageURL)
            } catch {
                throw .compilationFailed("MLModel.compileModel failed: \(error.localizedDescription)")
            }
            return try storeCompiledBundle(at: compiledTemp, forKey: key)
        }

        /// Enforces `maxCacheBytes` by evicting the least-recently-used `.mlmodelc` directories
        /// while never deleting `protectedURL`.
        @discardableResult
        public func evictLRUIfNeeded(keeping protectedURL: URL? = nil) -> Int {
            let fm = FileManager.default
            guard
                let items = try? fm.contentsOfDirectory(
                    at: cacheDirectory,
                    includingPropertiesForKeys: [.contentModificationDateKey, .isDirectoryKey],
                    options: [.skipsHiddenFiles])
            else { return 0 }

            struct Entry {
                let url: URL
                let mtime: Date
                let bytes: Int64
            }

            var entries: [Entry] = []
            var totalBytes: Int64 = 0
            for url in items where url.pathExtension == "mlmodelc" {
                let vals = try? url.resourceValues(forKeys: [.contentModificationDateKey])
                let size = Self.directorySizeBytes(at: url)
                totalBytes += size
                entries.append(Entry(url: url, mtime: vals?.contentModificationDate ?? .distantPast, bytes: size))
            }
            guard totalBytes > maxCacheBytes else { return 0 }

            let sortedOldestFirst = entries.sorted { $0.mtime < $1.mtime }
            var evicted = 0
            let protectedPath = protectedURL?.standardizedFileURL.path
            for entry in sortedOldestFirst where totalBytes > maxCacheBytes {
                if let protectedPath, entry.url.standardizedFileURL.path == protectedPath { continue }
                if (try? fm.removeItem(at: entry.url)) != nil {
                    totalBytes -= entry.bytes
                    evicted += 1
                }
            }
            return evicted
        }

        private static func directorySizeBytes(at url: URL) -> Int64 {
            guard
                let enumerator = FileManager.default.enumerator(
                    at: url,
                    includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey])
            else { return 0 }
            var sum: Int64 = 0
            for case let fileURL as URL in enumerator {
                if let vals = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                    vals.isRegularFile == true, let sz = vals.fileSize
                {
                    sum += Int64(sz)
                }
            }
            return sum
        }
    }
#endif
