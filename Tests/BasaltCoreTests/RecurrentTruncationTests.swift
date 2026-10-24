import BasaltCore
import Testing

@Suite("Recurrent cache truncation")
struct RecurrentTruncationTests {
    private func cache(_ policy: KeyValueCacheEviction) throws -> InMemoryKeyValueCache {
        let geometry = try LinearAttentionGeometry(
            convolutionWidth: 2, keyHeadCount: 1, valueHeadCount: 1,
            keyHeadDimension: 2, valueHeadDimension: 2, valueHeadOrder: .tiled)
        return try InMemoryKeyValueCache(
            shape: KeyValueCacheShape(
                layerCount: 2, keyValueHeadCount: 1, headDimension: 2, capacity: 3,
                storage: .none(.float32), eviction: policy,
                recurrent: RecurrentStateShape(geometry: geometry, layerCount: 1), budgetBytes: 1 << 20))
    }

    private func fill(_ cache: InMemoryKeyValueCache, count: Int) throws {
        var tensor = MutableTensor(dataType: .float32, shape: try TensorShape([2, 1]))
        tensor.withMutableSpan(of: Float.self) { values in
            values[0] = 1
            values[1] = 2
        }
        let plane = try tensor.view()
        for _ in 0 ..< count {
            for layer in 0 ..< 2 { try cache.append(keys: plane, values: plane, layer: layer, tokenCount: 1) }
        }
        cache.recurrentState?.advance(by: count)
    }

    @Test(arguments: KeyValueCacheEviction.allCases, [false, true])
    func `shrinking a coherent hybrid cache refuses both entry points without changing history`(
        policy: KeyValueCacheEviction, allLayers: Bool
    ) throws {
        let cache = try cache(policy)
        let count = policy == .slidingWindow ? 5 : 3
        try fill(cache, count: count)
        #expect(throws: EngineError.self) {
            if allLayers { try cache.truncate(toLength: 2) } else { try cache.truncate(toLength: 2, layer: 0) }
        }
        #expect(cache.length(ofLayer: 0) == 3 && cache.length(ofLayer: 1) == 3)
        #expect(cache.evictedCount(ofLayer: 0) == count - 3)
        #expect(cache.recurrentState?.consumedTokenCount == count)
    }

    @Test(arguments: KeyValueCacheEviction.allCases)
    func `a whole-cache no-op uses resident not absolute length`(policy: KeyValueCacheEviction) throws {
        let cache = try cache(policy)
        try fill(cache, count: policy == .slidingWindow ? 5 : 3)
        try cache.truncate(toLength: 3)
        try cache.truncate(toLength: 3, layer: 0)
        #expect(cache.length(ofLayer: 0) == 3 && cache.length(ofLayer: 1) == 3)
    }

    @Test func `a later layer mismatch leaves an otherwise permissible earlier trim untouched`() throws {
        let cache = try cache(.slidingWindow)
        try fill(cache, count: 5)
        let tensor = MutableTensor(dataType: .float32, shape: try TensorShape([2, 1]))
        let plane = try tensor.view()
        try cache.append(keys: plane, values: plane, layer: 1, tokenCount: 1)
        let store = try #require(cache.recurrentState)
        store.reset()
        store.advance(by: 4)
        #expect(throws: EngineError.self) { try cache.truncate(toLength: 2) }
        #expect(cache.length(ofLayer: 0) == 3 && cache.length(ofLayer: 1) == 3)
        #expect(cache.evictedCount(ofLayer: 0) == 2 && cache.evictedCount(ofLayer: 1) == 3)
        #expect(store.consumedTokenCount == 4)
    }

    @Test func `a restored recurrent position permits attention history to catch up`() throws {
        let cache = try cache(.slidingWindow)
        try fill(cache, count: 5)
        let store = try #require(cache.recurrentState)
        store.reset()
        store.advance(by: 4)
        try cache.truncate(toLength: 2)
        #expect(cache.length(ofLayer: 0) == 2 && cache.length(ofLayer: 1) == 2)
        #expect(cache.evictedCount(ofLayer: 0) == 2)
        #expect(store.consumedTokenCount == 4)
    }
}
