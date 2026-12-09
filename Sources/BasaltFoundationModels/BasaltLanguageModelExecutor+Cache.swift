import BasaltCore
import BasaltMetal
import BasaltText
import Foundation

/// KV-cache lifecycle, compiled prefill preparation, and dense/hybrid prefix reuse for `RuntimeActor`.
extension RuntimeActor {
    func ensurePrepared() async throws {
        guard !preparedDecode else { return }
        preparedDecode = true
        if let metal = metalBackend {
            let cache = try MetalKeyValueCache(shape: try makeShape(), on: metal)
            let (prepared, _) = await model.preparingDecode(over: cache)
            model = prepared
        }
    }

    func ensureCompiledPrefills(over cache: any KeyValueCache) async {
        guard !preparedPrefillWidths, metalBackend != nil else { return }
        preparedPrefillWidths = true
        let candidates = [4, 8, 16, 32, 64, 128, 256].filter { $0 <= configuration.contextCapacity }
        guard !candidates.isEmpty else { return }
        let (prepared, _) = await model.preparingPrefill(widths: candidates, over: cache)
        model = prepared
    }

    func ensureSpeculativePrefills(over cache: any KeyValueCache) async {
        guard !preparedSpeculativeWidths, metalBackend != nil else { return }
        preparedSpeculativeWidths = true
        let (prepared, _) = await model.preparingPrefill(widths: [2, 3, 4, 5, 6, 7, 8], over: cache)
        model = prepared
    }

    func makeCache() throws(EngineError) -> any KeyValueCache {
        let shape = try makeShape()
        if let metal = metalBackend { return try MetalKeyValueCache(shape: shape, on: metal) }
        return try InMemoryKeyValueCache(shape: shape)
    }

    func makeShape() throws(EngineError) -> KeyValueCacheShape {
        try KeyValueCacheShape(
            architecture: architecture,
            capacity: configuration.contextCapacity,
            budgetBytes: configuration.cacheBudgetBytes,
            support: model.support)
    }

    func prepareCacheForPrefix(
        _ prompt: [Int]
    ) throws(EngineError) -> (cache: any KeyValueCache, reusedPrefixCount: Int) {
        let cache: any KeyValueCache
        if let existing = reusableCache {
            cache = existing
        } else {
            let created = try makeCache()
            reusableCache = created
            cache = created
        }
        if model.architecture.hybrid != nil {
            return prepareHybridPrefix(cache: cache, prompt: prompt)
        }
        guard !cachedTokens.isEmpty, prompt.count > 1 else {
            cache.reset()
            cachedTokens.removeAll(keepingCapacity: true)
            return (cache, 0)
        }
        var common = 0
        let limit = Swift.min(cachedTokens.count, prompt.count - 1)
        while common < limit, cachedTokens[common] == prompt[common] { common += 1 }
        guard common > 0 else {
            cache.reset()
            cachedTokens.removeAll(keepingCapacity: true)
            return (cache, 0)
        }
        do {
            for layer in 0 ..< cache.layerCount {
                let resident = cache.length(ofLayer: layer)
                guard resident >= common else {
                    cache.reset()
                    cachedTokens.removeAll(keepingCapacity: true)
                    return (cache, 0)
                }
                if resident > common { try cache.truncate(toLength: common, layer: layer) }
            }
            cachedTokens = Array(cachedTokens.prefix(common))
            return (cache, common)
        } catch {
            cache.reset()
            cachedTokens.removeAll(keepingCapacity: true)
            return (cache, 0)
        }
    }

    func recordResidentSequence(prompt: [Int], emitted: [Int], cache: any KeyValueCache) {
        guard model.layerCount > 0 else {
            cachedTokens.removeAll(keepingCapacity: true)
            return
        }
        let resident = cache.length(ofLayer: 0)
        let full = prompt + emitted
        cachedTokens = Array(full.prefix(Swift.min(resident, full.count)))
    }
}
