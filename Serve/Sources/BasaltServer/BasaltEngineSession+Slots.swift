import BasaltCore
import BasaltMetal
import Foundation

extension BasaltEngineSession {
    func ensureSpeculativePrefills(over cache: any KeyValueCache) async {
        guard !preparedSpeculativeWidths, metal != nil else { return }
        preparedSpeculativeWidths = true
        let (prepared, _) = await model.preparingPrefill(widths: [2, 3, 4, 5, 6, 7, 8], over: cache)
        model = prepared
    }

    func prepareSlotForPrefix(
        _ prompt: [Int]
    ) throws(EngineError) -> (slotIndex: Int, cache: any KeyValueCache, reusedPrefixCount: Int) {
        slotTick &+= 1
        // 1. Search warm RAM slots for a meaningful shared prompt prefix (attention-only models).
        if model.architecture.hybrid == nil, prompt.count > 1,
            let hit = matchWarmRAMSlot(for: prompt)
        {
            return hit
        }

        // 2. Allocate/evict an LRU slot, then probe the cold-SSD prefix/boundary snapshot store.
        let chosenIdx = try selectSlotForAllocation()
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

    func recordResidentSequence(
        slotIndex: Int, prompt: [Int], emitted: [Int], cache: any KeyValueCache
    ) {
        guard slotIndex < slots.count else { return }
        if let ssdStore, let metalCache = cache as? MetalKeyValueCache,
            kvCachePrecision == .float16 || kvCachePrecision == .float32
        {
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
        guard model.architecture.hybrid == nil, model.layerCount > 0 else {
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

    static func makeShape(
        architecture: ArchitectureMetadata,
        support: ArchitectureSupport,
        capacity: Int,
        precision: KVCachePrecision,
        budgetBytes: Int
    ) throws(EngineError) -> KeyValueCacheShape {
        let hasLayerVariation =
            architecture.hybrid != nil
            || support.kvOwnerLayerCount != architecture.layerCount
            || architecture.layerAttention != nil
        let effectiveStorage: QuantisationScheme =
            hasLayerVariation && (precision == .kivi4 || precision == .kivi2)
            ? .none(.float16) : precision.storage
        return try KeyValueCacheShape(
            architecture: architecture,
            capacity: capacity,
            storage: effectiveStorage,
            eviction: .refuse,
            budgetBytes: budgetBytes,
            support: support)
    }

    // MARK: - Slot Pool Internals

    private func matchWarmRAMSlot(
        for prompt: [Int]
    ) -> (slotIndex: Int, cache: any KeyValueCache, reusedPrefixCount: Int)? {
        var bestIdx: Int?
        var bestLen = 0
        for idx in slots.indices {
            let common = Self.commonPrefixLength(slots[idx].tokens, prompt)
            if common > bestLen {
                bestLen = common
                bestIdx = idx
            }
        }
        guard let idx = bestIdx, bestLen > 0 else { return nil }
        let slotTotal = Swift.max(slots[idx].tokens.count, 1)
        let meaningfulMatch =
            slots.count >= slotCount || bestLen * 3 >= slotTotal || bestLen >= 16
        guard meaningfulMatch else { return nil }
        let cache = slots[idx].cache
        if Self.truncateCache(cache, to: bestLen) {
            slots[idx].tokens = Array(slots[idx].tokens.prefix(bestLen))
            slots[idx].lastUsed = slotTick
            return (idx, cache, bestLen)
        }
        cache.reset()
        slots[idx].tokens.removeAll(keepingCapacity: true)
        slots[idx].lastUsed = slotTick
        return (idx, cache, 0)
    }

    private func selectSlotForAllocation() throws(EngineError) -> Int {
        if let emptyIdx = slots.firstIndex(where: { $0.tokens.isEmpty }) {
            return emptyIdx
        }
        if slots.isEmpty {
            let created = try makeCache()
            slots.append(PrefixCacheSlot(cache: created, tokens: [], lastUsed: slotTick))
            return 0
        }
        if slots.count < slotCount, let created = try? makeCache() {
            slots.append(PrefixCacheSlot(cache: created, tokens: [], lastUsed: slotTick))
            return slots.count - 1
        }
        return slots.indices.min(by: { slots[$0].lastUsed < slots[$1].lastUsed }) ?? 0
    }

    private func restoreFromSSDIfAvailable(
        slotIndex: Int, cache: any KeyValueCache, prompt: [Int]
    ) -> Int? {
        guard let ssdStore, let metalCache = cache as? MetalKeyValueCache, prompt.count > 2 else {
            return nil
        }
        var candidates = Array(savedSSDBoundaries)
        candidates.append(prompt.count - 1)
        for stride in [16, 32, 64, 128, 256, 512, 1024] where stride < prompt.count {
            candidates.append(stride)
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
