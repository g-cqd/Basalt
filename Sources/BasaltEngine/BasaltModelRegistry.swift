import BasaltCore
public import Foundation

/// Multi-model lifecycle manager for `--model-dir` serving (inspired by `oMLX`'s ModelManager):
/// - Discovers `.gguf` files and MLX directories under `modelDirectory` (plus any explicitly pinned models).
/// - Loads models lazily on first request, supports pinned models (`pinnedNames`), enforces a maximum
///   loaded model count (`maxLoadedModels`) via LRU eviction of unpinned models, and supports idle TTL
///   unloading (`idleTTLSeconds`) plus named **profiles** (`model:fast`, `model:thinking`, `model:json`).
public actor BasaltModelRegistry {
    public struct Profile: Sendable, Equatable {
        public let name: String
        public let defaultTemperature: Float?
        public let defaultMaxTokens: Int?
        public let systemPrefix: String?
        /// Whether a reasoning model thinks, unless the request says; `nil` leaves it to the request.
        public let thinking: BasaltEngineSession.ThinkingMode?

        public init(
            name: String,
            defaultTemperature: Float? = nil,
            defaultMaxTokens: Int? = nil,
            systemPrefix: String? = nil,
            thinking: BasaltEngineSession.ThinkingMode? = nil
        ) {
            self.name = name
            self.defaultTemperature = defaultTemperature
            self.defaultMaxTokens = defaultMaxTokens
            self.systemPrefix = systemPrefix
            self.thinking = thinking
        }
    }

    public struct Entry: Sendable {
        public let id: String
        public let url: URL
        public let byteSize: Int64
        public let isLoaded: Bool
        public let isPinned: Bool
    }

    private struct LoadedSlot {
        let session: BasaltEngineSession
        var lastUsed: Date
        let isPinned: Bool
    }

    public let defaultModelID: String?
    public let maxLoadedModels: Int
    public let idleTTLSeconds: TimeInterval
    private let contextCapacity: Int
    private let kvCachePrecision: KVCachePrecision
    private let slotCount: Int
    private let ssdCacheDirectory: URL?
    private let acceleratorMode: AcceleratorMode
    private let samplingDefaults: SamplingDefaults?
    /// Whether models loaded on demand precompile prefill widths at load rather than on the first request.
    private let precompilePrefill: Bool
    /// Whether models loaded on demand lock their weights in memory (`--mlock`).
    private let lockWeights: Bool
    private var catalog: [String: (url: URL, byteSize: Int64)] = [:]
    private var pinnedIDs: Set<String>
    private var loaded: [String: LoadedSlot] = [:]
    /// Deduplicates concurrent lazy loads per model ID across actor suspension points so two
    /// simultaneous requests never double-load a multi-gigabyte model or leak an overwritten session.
    private var inFlight: [String: Task<BasaltEngineSession, any Error>] = [:]

    public static let builtInProfiles: [String: Profile] = [
        "fast": Profile(name: "fast", defaultTemperature: 0.0, defaultMaxTokens: 512, thinking: .disabled),
        "thinking": Profile(
            name: "thinking", defaultTemperature: 0.6, defaultMaxTokens: 4096,
            systemPrefix: "Think step by step carefully before answering.", thinking: .enabled),
        "concise": Profile(
            name: "concise", defaultTemperature: 0.0, defaultMaxTokens: 256,
            systemPrefix: "Be concise and direct.", thinking: .disabled)
    ]

    /// Creates a registry backed by an already-loaded primary session (single-model mode) or a directory.
    public init(
        primarySession: BasaltEngineSession? = nil,
        modelDirectory: URL? = nil,
        pinnedModels: Set<String> = [],
        maxLoadedModels: Int = 2,
        idleTTLSeconds: TimeInterval = 600,
        contextCapacity: Int = 4096,
        kvCachePrecision: KVCachePrecision = .float16,
        slotCount: Int = 4,
        ssdCacheDirectory: URL? = nil,
        acceleratorMode: AcceleratorMode = .metal,
        samplingDefaults: SamplingDefaults? = nil,
        precompilePrefill: Bool = false,
        lockWeights: Bool = false
    ) {
        self.precompilePrefill = precompilePrefill
        self.lockWeights = lockWeights
        self.pinnedIDs = pinnedModels
        self.maxLoadedModels = Swift.max(1, maxLoadedModels)
        self.idleTTLSeconds = Swift.max(30, idleTTLSeconds)
        self.contextCapacity = contextCapacity
        self.kvCachePrecision = kvCachePrecision
        self.slotCount = slotCount
        self.ssdCacheDirectory = ssdCacheDirectory
        self.acceleratorMode = acceleratorMode
        self.samplingDefaults = samplingDefaults

        if let primarySession {
            let id = primarySession.modelName
            let size = Self.fileSize(of: primarySession.modelURL)
            self.catalog[id] = (primarySession.modelURL, size)
            self.pinnedIDs.insert(id)
            self.loaded[id] = LoadedSlot(session: primarySession, lastUsed: Date(), isPinned: true)
            self.defaultModelID = id
        } else {
            self.defaultModelID = nil
        }

        if let modelDirectory {
            for (id, info) in Self.discoverModels(in: modelDirectory) where self.catalog[id] == nil {
                self.catalog[id] = info
            }
        }
    }

    /// Parses `"model-id:profile"` into `(baseModelID, Profile?)`.
    public static func splitProfile(_ requested: String) -> (modelID: String, profile: Profile?) {
        guard let colon = requested.lastIndex(of: ":") else { return (requested, nil) }
        let suffix = String(requested[requested.index(after: colon)...])
        guard let profile = builtInProfiles[suffix] else { return (requested, nil) }
        let base = String(requested[..<colon])
        return (base, profile)
    }

    /// Lists every discovered model in sorted order with load/pin state.
    public func listModels() -> [Entry] {
        catalog.keys.sorted()
            .compactMap { id in
                guard let info = catalog[id] else { return nil }
                return Entry(
                    id: id, url: info.url, byteSize: info.byteSize,
                    isLoaded: loaded[id] != nil, isPinned: pinnedIDs.contains(id))
            }
    }

    /// Resolves `requestedModel` (supporting `model:profile` and fallback to default model), lazily
    /// loading from disk and evicting LRU unpinned models when `loaded.count >= maxLoadedModels`.
    public func session(
        for requestedModel: String?
    ) async throws -> (session: BasaltEngineSession, profile: Profile?) {
        evictExpiredLocked(now: Date())
        let raw = requestedModel?.trimmingCharacters(in: .whitespacesAndNewlines)
        let (baseName, profile) =
            if let raw, !raw.isEmpty { Self.splitProfile(raw) } else { ("", nil) }

        let targetID: String
        if !baseName.isEmpty, catalog[baseName] != nil {
            targetID = baseName
        } else if let def = defaultModelID, catalog[def] != nil {
            targetID = def
        } else if let first = catalog.keys.sorted().first {
            targetID = first
        } else {
            throw EngineError.missingTensor(name: requestedModel ?? "default-model")
        }

        if var existing = loaded[targetID] {
            existing.lastUsed = Date()
            loaded[targetID] = existing
            return (existing.session, profile)
        }

        if let pending = inFlight[targetID] {
            let session = try await pending.value
            if var existing = loaded[targetID] {
                existing.lastUsed = Date()
                loaded[targetID] = existing
                return (existing.session, profile)
            }
            return (session, profile)
        }

        evictIfAtCapacityLocked()
        guard let info = catalog[targetID] else {
            throw EngineError.missingTensor(name: targetID)
        }
        let url = info.url
        let cap = contextCapacity
        let precision = kvCachePrecision
        let slots = slotCount
        let ssdDir = ssdCacheDirectory
        let accel = acceleratorMode
        let defaults = samplingDefaults
        let precompile = precompilePrefill
        let lockMem = lockWeights
        let loadTask = Task<BasaltEngineSession, any Error> {
            try await BasaltEngineSession(
                modelURL: url,
                modelName: targetID,
                contextCapacity: cap,
                kvCachePrecision: precision,
                slotCount: slots,
                ssdCacheDirectory: ssdDir,
                acceleratorMode: accel,
                samplingDefaults: defaults,
                precompilePrefill: precompile,
                lockWeights: lockMem)
        }
        inFlight[targetID] = loadTask
        defer { inFlight.removeValue(forKey: targetID) }
        let session = try await loadTask.value

        if var existing = loaded[targetID] {
            existing.lastUsed = Date()
            loaded[targetID] = existing
            let keeper = existing.session
            if keeper !== session {
                await session.unload()
            }
            return (keeper, profile)
        }
        evictIfAtCapacityLocked()
        loaded[targetID] = LoadedSlot(
            session: session, lastUsed: Date(), isPinned: pinnedIDs.contains(targetID))
        return (session, profile)
    }

    /// Unloads any unpinned models idle longer than `idleTTLSeconds`.
    public func evictExpired(now: Date = Date()) {
        evictExpiredLocked(now: now)
    }

    private func evictExpiredLocked(now: Date) {
        let expired = loaded.filter { !$0.value.isPinned && now.timeIntervalSince($0.value.lastUsed) > idleTTLSeconds }
        for key in expired.keys { loaded.removeValue(forKey: key) }
    }

    private func evictIfAtCapacityLocked() {
        while loaded.count >= maxLoadedModels {
            guard
                let victim =
                    loaded
                    .filter({ !$0.value.isPinned })
                    .min(by: { $0.value.lastUsed < $1.value.lastUsed })?
                    .key
            else { break }
            loaded.removeValue(forKey: victim)
        }
    }

    /// Scans `directory` for `.gguf` files and MLX directories (containing `config.json` + `.safetensors`).
    /// Canonicalizes symlinks and rejects any entry whose resolved target escapes `directory`.
    public static func discoverModels(in directory: URL) -> [String: (url: URL, byteSize: Int64)] {
        let canonicalRoot = directory.resolvingSymlinksInPath().standardizedFileURL
        let rootPrefix = canonicalRoot.path.hasSuffix("/") ? canonicalRoot.path : canonicalRoot.path + "/"
        guard
            let items = try? FileManager.default.contentsOfDirectory(
                at: canonicalRoot, includingPropertiesForKeys: [.isDirectoryKey, .fileSizeKey],
                options: .skipsHiddenFiles)
        else { return [:] }
        var found: [String: (url: URL, byteSize: Int64)] = [:]
        for item in items {
            let resolved = item.resolvingSymlinksInPath().standardizedFileURL
            guard resolved.path.hasPrefix(rootPrefix) else { continue }
            if item.pathExtension.lowercased() == "gguf" {
                let id = item.deletingPathExtension().lastPathComponent
                guard isSafeModelID(id) else { continue }
                found[id] = (resolved, fileSize(of: resolved))
            } else if (try? resolved.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true {
                let cfg = resolved.appendingPathComponent("config.json").resolvingSymlinksInPath().standardizedFileURL
                guard cfg.path.hasPrefix(rootPrefix), FileManager.default.fileExists(atPath: cfg.path) else {
                    continue
                }
                let id = item.lastPathComponent
                guard isSafeModelID(id) else { continue }
                found[id] = (resolved, fileSize(of: resolved))
            }
        }
        return found
    }

    private static func isSafeModelID(_ value: String) -> Bool {
        guard !value.isEmpty, value.utf8.count <= 160, !value.hasPrefix("."), !value.contains(".."),
            !value.contains("/"), !value.contains("\\")
        else { return false }
        return value.utf8.allSatisfy { $0 >= 0x20 && $0 != 0x7F }
    }

    private static func fileSize(of url: URL) -> Int64 {
        let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
        return (attrs?[.size] as? Int64) ?? 0
    }
}
