import BasaltCore
import Synchronization
import Testing

@testable import BasaltMetal

@Suite("Device recurrent truncation")
struct MetalRecurrentTruncationTests {
    private func cache(_ policy: KeyValueCacheEviction, on backend: MetalBackend) throws -> MetalKeyValueCache {
        let geometry = try LinearAttentionGeometry(
            convolutionWidth: 2, keyHeadCount: 1, valueHeadCount: 1,
            keyHeadDimension: 2, valueHeadDimension: 2, valueHeadOrder: .tiled)
        return try MetalKeyValueCache(
            shape: KeyValueCacheShape(
                layerCount: 2, keyValueHeadCount: 1, headDimension: 2, capacity: 3,
                storage: .none(.float32), eviction: policy,
                recurrent: RecurrentStateShape(geometry: geometry, layerCount: 1), budgetBytes: 1 << 20),
            on: backend)
    }

    private func fill(_ cache: MetalKeyValueCache, count: Int) throws {
        var tensor = MutableTensor(dataType: .float32, shape: try TensorShape([2, 1]))
        tensor.withMutableSpan(of: Float.self) { values in
            values[0] = 1
            values[1] = 2
        }
        let plane = try tensor.view()
        for _ in 0 ..< count {
            for layer in 0 ..< 2 { try cache.append(keys: plane, values: plane, layer: layer, tokenCount: 1) }
        }
        cache.recurrentStore?.advance(by: count)
    }

    @Test(arguments: KeyValueCacheEviction.allCases, [false, true])
    func `neither device truncation entry point leaves recurrent history ahead`(
        policy: KeyValueCacheEviction, allLayers: Bool
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let cache = try cache(policy, on: backend)
        try fill(cache, count: policy == .slidingWindow ? 5 : 3)
        let before = try cache.snapshot()
        #expect(throws: EngineError.self) {
            if allLayers { try cache.truncate(toLength: 2) } else { try cache.truncate(toLength: 2, layer: 0) }
        }
        #expect(try cache.snapshot() == before)
    }

    @Test(arguments: KeyValueCacheEviction.allCases)
    func `a whole-cache no-op does not discard the devices batch-start state`(policy: KeyValueCacheEviction) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let cache = try cache(policy, on: backend)
        let count = policy == .slidingWindow ? 5 : 3
        try fill(cache, count: count)
        cache.uploadRecurrentState()
        cache.noteBatchStart(consumed: count)
        try cache.truncate(toLength: 3)
        try cache.truncate(toLength: 3, layer: 0)
        #expect(cache.holdsBatchStartState)
        #expect(cache.recurrentAuthority.withLock { $0 } == .coherent)
        #expect(cache.statePosition == count)
    }

    @Test(arguments: KeyValueCacheEviction.allCases)
    func `the generalized absolute trim preserves device no ops and refuses stale recurrence`(
        policy: KeyValueCacheEviction
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let cache = try cache(policy, on: backend)
        let count = policy == .slidingWindow ? 5 : 3
        try fill(cache, count: count)
        cache.uploadRecurrentState()
        cache.noteBatchStart(consumed: count)
        let interface: any DecoderCache = cache
        try interface.truncate(toPosition: count)
        #expect(cache.holdsBatchStartState)
        #expect(cache.statePosition == count)
        #expect(throws: EngineError.self) { try interface.truncate(toPosition: count - 1) }
        #expect(cache.length(ofLayer: 0) == 3)
        #expect(cache.length(ofLayer: 1) == 3)
        #expect(cache.holdsBatchStartState)
        #expect(cache.recurrentAuthority.withLock { $0 } == .coherent)
    }

    @Test func `checkpoint restoration aligns recurrence before trimming attention`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let cache = try cache(.refuse, on: backend)
        try fill(cache, count: 2)
        let expected = try cache.snapshot()
        try cache.saveCheckpoint()
        try fill(cache, count: 1)
        let store = try #require(cache.recurrentState)
        store.withState(ofRecurrentLayer: 0) { convolution, delta in
            convolution.withMutableSpan(of: Float.self) { $0[0] = 7 }
            delta.withMutableSpan(of: Float.self) { $0[0] = 9 }
        }
        #expect(try cache.snapshot() != expected)
        try cache.restoreCheckpoint()
        #expect(try cache.snapshot() == expected)
    }
}
