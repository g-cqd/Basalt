import BasaltCore
import BasaltMetal
import Foundation

extension BasaltEngineSession {
    func ensureCompiledPrefills(over cache: any KeyValueCache) async {
        guard !preparedPrefillWidths, metal != nil else { return }
        preparedPrefillWidths = true
        let candidates = [8, 32, 128, 512]
            .filter {
                $0 <= contextCapacity && model.compiledPrefills[$0] == nil
            }
        guard !candidates.isEmpty else { return }
        let (prepared, _) = await model.preparingPrefill(widths: candidates, over: cache)
        model = prepared
    }

    func ensureSpeculativePrefills(over cache: any KeyValueCache) async {
        guard !preparedSpeculativeWidths, metal != nil else { return }
        preparedSpeculativeWidths = true
        let candidates = [2, 3, 4, 5, 6, 7, 8]
            .filter {
                $0 <= contextCapacity && model.compiledPrefills[$0] == nil
            }
        guard !candidates.isEmpty else { return }
        let (prepared, _) = await model.preparingPrefill(widths: candidates, over: cache)
        model = prepared
    }

    /// Exclusively leases a KV-cache slot for `prompt`, waiting asynchronously (cancellation-safe)
    /// when all `slotCount` slots are currently leased by overlapping requests.
    /// Callers MUST pair every successful return with `releaseSlot(slotIndex)` via `defer`.
    func acquireSlotForPrefix(
        _ prompt: [Int]
    ) async throws -> (slotIndex: Int, cache: any KeyValueCache, reusedPrefixCount: Int) {
        while true {
            try Task.checkCancellation()
            guard !isUnloaded else {
                throw EngineError.unsupportedOperation(
                    backend: "engine", operation: "Session has been unloaded.")
            }
            if let acquired = try tryAcquireSlotForPrefix(prompt) {
                return acquired
            }
            try await waitForAvailableSlot()
        }
    }

    func releaseSlot(_ slotIndex: Int) {
        guard slotIndex >= 0, slotIndex < slots.count else { return }
        slots[slotIndex].inUse = false
        if !slotWaiters.isEmpty {
            let next = slotWaiters.removeFirst()
            next.continuation.resume()
        }
    }

    private func tryAcquireSlotForPrefix(
        _ prompt: [Int]
    ) throws(EngineError) -> (slotIndex: Int, cache: any KeyValueCache, reusedPrefixCount: Int)? {
        slotTick &+= 1
        // 1. Search idle warm RAM slots for a shared prompt prefix: truncation for attention-only models, the prefix
        //    checkpoint for hybrid ones.
        if prompt.count > 1,
            let hit = model.architecture.hybrid == nil
                ? matchWarmRAMSlot(for: prompt) : matchCheckpointedSlot(for: prompt)
        {
            slots[hit.slotIndex].inUse = true
            return hit
        }

        // 2. Pick an idle/new/LRU slot; return nil if every slot is currently leased.
        guard let chosenIdx = try selectIdleSlotForAllocation() else {
            return nil
        }
        slots[chosenIdx].inUse = true
        let cache = slots[chosenIdx].cache
        slots[chosenIdx].lastUsed = slotTick

        if let reused = restoreFromSSDIfAvailable(
            slotIndex: chosenIdx, cache: cache, prompt: prompt)
        {
            return (chosenIdx, cache, reused)
        }

        cache.reset()
        slots[chosenIdx].tokens.removeAll(keepingCapacity: true)
        return (chosenIdx, cache, 0)
    }

    private func waitForAvailableSlot() async throws {
        nextSlotWaiterID &+= 1
        let waiterID = nextSlotWaiterID
        await withTaskCancellationHandler {
            await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                if Task.isCancelled || hasIdleSlotCapacity {
                    continuation.resume()
                    return
                }
                slotWaiters.append(SlotWaiter(id: waiterID, continuation: continuation))
            }
        } onCancel: {
            Task { await self.cancelSlotWaiter(id: waiterID) }
        }
        try Task.checkCancellation()
    }

    private func cancelSlotWaiter(id: UInt64) {
        guard let idx = slotWaiters.firstIndex(where: { $0.id == id }) else { return }
        let waiter = slotWaiters.remove(at: idx)
        waiter.continuation.resume()
    }

    private var hasIdleSlotCapacity: Bool {
        slots.contains(where: { !$0.inUse }) || slots.count < slotCount
    }

    func recordResidentSequence(
        slotIndex: Int, prompt: [Int], emitted: [Int], cache: any KeyValueCache
    ) {
        guard slotIndex < slots.count else { return }
        if let ssdStore, let metalCache = cache as? MetalKeyValueCache {
            let full = prompt + emitted
            let resident = metalCache.length(ofLayer: 0)
            let snapLen = Swift.min(resident, full.count)
            if snapLen >= 4 {
                let snapTokens = Array(full.prefix(snapLen))
                if let payload = try? metalCache.exportPrefixSnapshot(
                    modelFingerprint: modelName, tokens: snapTokens)
                {
                    try? ssdStore.save(payload)
                    savedSSDBoundaries.insert(snapLen)
                }
            }
        }
        // Hybrid models keep the sequence too: their reuse restores the prefix checkpoint, and matching it needs the
        // tokens it was taken after.
        guard model.layerCount > 0 else {
            slots[slotIndex].tokens.removeAll(keepingCapacity: true)
            return
        }
        let resident = cache.length(ofLayer: 0)
        let full = prompt + emitted
        slots[slotIndex].tokens = Array(full.prefix(Swift.min(resident, full.count)))
        slots[slotIndex].lastUsed = slotTick
    }

    func makeCache() throws(EngineError) -> any KeyValueCache {
        let shape = try Self.makeShape(
            architecture: architecture, support: model.support,
            capacity: contextCapacity, precision: kvCachePrecision,
            budgetBytes: cacheBudgetBytes)
        if let metal { return try MetalKeyValueCache(shape: shape, on: metal) }
        return try InMemoryKeyValueCache(shape: shape)
    }

    func makeOrReuseDraftCache(for draft: LanguageModel) throws(EngineError) -> any KeyValueCache {
        if let existing = reusableDraftCache {
            existing.reset()
            return existing
        }
        let shape = try Self.makeShape(
            architecture: draft.architecture, support: draft.support,
            capacity: contextCapacity, precision: .float16,
            budgetBytes: cacheBudgetBytes / 2)
        let created: any KeyValueCache =
            if let metal {
                try MetalKeyValueCache(shape: shape, on: metal)
            } else {
                try InMemoryKeyValueCache(shape: shape)
            }
        reusableDraftCache = created
        return created
    }

    /// Resolves the effective KV storage scheme for `architecture` and `support`.
    /// Uniform-attention hybrid models (`qwen35`, `qwen35moe`) keep quantized KV caches (`kivi4`/`tq4`), saving
    /// 3.5× KV RAM, while heterogeneous per-layer attention geometry or shared-KV layers fall back to FP16.
    static func effectiveKVStorage(
        architecture: ArchitectureMetadata,
        support: ArchitectureSupport,
        precision: KVCachePrecision
    ) -> QuantisationScheme {
        let hasSharedKV = support.sharedKVSourceLayer.contains { $0 != nil }
        let requiresFloatingKV = architecture.layerAttention != nil || hasSharedKV
        let isQuantised =
            precision == .kivi4 || precision == .kivi2 || precision == .tq4 || precision == .tq2
        return (requiresFloatingKV && isQuantised) ? .none(.float16) : precision.storage
    }

    static func makeShape(
        architecture: ArchitectureMetadata,
        support: ArchitectureSupport,
        capacity: Int,
        precision: KVCachePrecision,
        budgetBytes: Int
    ) throws(EngineError) -> KeyValueCacheShape {
        let effectiveStorage = Self.effectiveKVStorage(
            architecture: architecture, support: support, precision: precision)
        return try KeyValueCacheShape(
            architecture: architecture,
            capacity: capacity,
            storage: effectiveStorage,
            eviction: .refuse,
            budgetBytes: budgetBytes,
            support: support)
    }

    // MARK: - Slot Pool Internals

    func matchWarmRAMSlot(
        for prompt: [Int]
    ) -> (slotIndex: Int, cache: any KeyValueCache, reusedPrefixCount: Int)? {
        var bestIdx: Int?
        var bestLen = 0
        for idx in slots.indices where !slots[idx].inUse {
            let common = Self.commonPrefixLength(slots[idx].tokens, prompt)
            if common > bestLen {
                bestLen = common
                bestIdx = idx
            }
        }
        // At least one prompt token is left to prefill: the next token's logits come from it.
        bestLen = Swift.min(bestLen, prompt.count - 1)
        guard let idx = bestIdx, bestLen > 0 else { return nil }
        let slotTotal = Swift.max(slots[idx].tokens.count, 1)
        let meaningfulMatch =
            slots.count >= slotCount || bestLen * 3 >= slotTotal || bestLen >= 16
        guard meaningfulMatch else { return nil }
        let cache = slots[idx].cache
        let layers = model.architecture.attentionLayerCount(upTo: model.layerCount)
        // A stream resumes only from a cache holding exactly the prefix in every slot it reads; a model whose layers
        // share keys and values leaves some empty, and starts afresh instead.
        if Self.truncateCache(cache, to: bestLen), (try? cache.requirePrefix(bestLen, layers: layers)) != nil {
            slots[idx].tokens = Array(slots[idx].tokens.prefix(bestLen))
            slots[idx].lastUsed = slotTick
            return (idx, cache, bestLen)
        }
        cache.reset()
        slots[idx].tokens.removeAll(keepingCapacity: true)
        slots[idx].lastUsed = slotTick
        return (idx, cache, 0)
    }

    private func selectIdleSlotForAllocation() throws(EngineError) -> Int? {
        if let emptyIdx = slots.firstIndex(where: { !$0.inUse && $0.tokens.isEmpty }) {
            return emptyIdx
        }
        if slots.isEmpty {
            let created = try makeCache()
            slots.append(PrefixCacheSlot(cache: created, tokens: [], lastUsed: slotTick))
            return 0
        }
        if slots.count < slotCount {
            if let created = try? makeCache() {
                slots.append(PrefixCacheSlot(cache: created, tokens: [], lastUsed: slotTick))
                return slots.count - 1
            }
        }
        let idleIndices = slots.indices.filter { !slots[$0].inUse }
        return idleIndices.min(by: { slots[$0].lastUsed < slots[$1].lastUsed })
    }

    /// Prefills up to the largest 256-token-aligned boundary below `prompt.count` and persists tiered
    /// `BSKV v2` disk snapshots (coarse tool/system milestones + fine tail) so brand-new prompts,
    /// `--thinking` toggles, and cross-directory sessions all restore 85–99% of large prefixes from NVMe
    /// with zero duplicate GPU prefill work.
    func prefillAndPersistSSDBoundaryIfNeeded(
        prompt: [Int],
        reusedPrefix: Int,
        cache: any KeyValueCache
    ) -> Int {
        guard let ssdStore, let metalCache = cache as? MetalKeyValueCache, prompt.count >= 512 else {
            return reusedPrefix
        }
        let fineBoundary = ((prompt.count - 1) / 256) * 256
        guard fineBoundary >= 256, reusedPrefix < fineBoundary else { return reusedPrefix }

        // Choose up to 3 ascending 256-aligned checkpoints:
        // - coarse (fine - 1536, >= 2048): captures static tool/MCP definitions across different working directories
        // - mid    (fine - 512,  >= 1024): captures static system + skills before variable user prompt / thinking tags
        // - fine   (floor256(N - 1)):      captures the full prompt prefix for follow-up / resumed turns
        var checkpoints: [Int] = []
        if fineBoundary >= 3_584 {
            let coarse = ((fineBoundary - 1_536) / 256) * 256
            if coarse > reusedPrefix { checkpoints.append(coarse) }
        }
        if fineBoundary >= 1_536 {
            let mid = ((fineBoundary - 512) / 256) * 256
            if mid > reusedPrefix && mid != checkpoints.last { checkpoints.append(mid) }
        }
        if fineBoundary > reusedPrefix && fineBoundary != checkpoints.last {
            checkpoints.append(fineBoundary)
        }

        var cursor = reusedPrefix
        for target in checkpoints {
            let slice = Array(prompt[cursor ..< target])
            let positions = Array(cursor ..< target)
            guard (try? model.logitsOfLastPosition(tokens: slice, positions: positions, cache: cache)) != nil else {
                return cursor
            }
            cursor = target
            let prefixTokens = Array(prompt.prefix(target))
            if let payload = try? metalCache.exportPrefixSnapshot(
                modelFingerprint: modelName, tokens: prefixTokens)
            {
                try? ssdStore.save(payload)
                savedSSDBoundaries.insert(target)
            }
        }
        return cursor
    }

    private func restoreFromSSDIfAvailable(
        slotIndex: Int, cache: any KeyValueCache, prompt: [Int]
    ) -> Int? {
        guard let ssdStore, let metalCache = cache as? MetalKeyValueCache, prompt.count > 2 else {
            return nil
        }
        var candidates = Array(savedSSDBoundaries)
        candidates.append(prompt.count - 1)
        for stride in [16, 32, 64, 128] where stride < prompt.count {
            candidates.append(stride)
        }
        for boundary in Swift.stride(from: 256, to: prompt.count, by: 256) {
            candidates.append(boundary)
        }
        guard
            let snap = ssdStore.loadLongestBoundary(
                modelFingerprint: modelName, prompt: prompt, candidateLengths: candidates)
        else { return nil }
        do {
            try metalCache.restorePrefixSnapshot(snap)
            slots[slotIndex].tokens = snap.tokens
            return snap.tokens.count
        } catch {
            cache.reset()
            return nil
        }
    }

    private static func commonPrefixLength(_ cached: [Int], _ prompt: [Int]) -> Int {
        let limit = Swift.min(cached.count, prompt.count - 1)
        var common = 0
        while common < limit, cached[common] == prompt[common] { common += 1 }
        return common
    }

    private static func truncateCache(
        _ cache: any KeyValueCache, to length: Int
    ) -> Bool {
        do {
            for layer in 0 ..< cache.layerCount {
                let resident = cache.length(ofLayer: layer)
                guard resident >= length else { return false }
                if resident > length { try cache.truncate(toLength: length, layer: layer) }
            }
            return true
        } catch {
            return false
        }
    }
}
