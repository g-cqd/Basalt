import BasaltBackends
import BasaltCore
import Testing

@Suite("Forward capacity recovery")
struct ForwardCapacityRecoveryTests {
    private struct Snapshot: Equatable {
        let lengths: [Int]
        let consumed: Int?
        let intact: Bool?
        let evicted: [Int]
        let bits: [[UInt32]]
    }

    private func snapshot(_ cache: any KeyValueCache) throws -> Snapshot {
        var bits: [[UInt32]] = []
        for layer in 0 ..< cache.shape.layerCount {
            let length = cache.length(ofLayer: layer)
            guard length > 0 else { continue }
            for head in 0 ..< cache.shape.keyValueHeadCount {
                for plane in [KeyValuePlane.keys, .values] {
                    var tensor = MutableTensor(
                        dataType: .float32, shape: try TensorShape([cache.shape.headDimension, length]))
                    try cache.read(plane, layer: layer, head: head, into: &tensor)
                    bits.append(try tensor.toFloat32Array().map(\.bitPattern))
                }
            }
        }
        let store = cache.recurrentState
        for layer in 0 ..< (store?.shape.layerCount ?? 0) {
            store?
                .withState(ofRecurrentLayer: layer) { convolution, delta in
                    for tensor in [convolution, delta] {
                        bits.append(
                            tensor.withSpan(of: Float.self) { values in
                                (0 ..< values.count).map { values[$0].bitPattern }
                            })
                    }
                }
        }
        return Snapshot(
            lengths: (0 ..< cache.shape.layerCount).map { cache.length(ofLayer: $0) },
            consumed: store?.consumedTokenCount, intact: store?.isIntact,
            evicted: (0 ..< cache.shape.layerCount).map { cache.evictedCount(ofLayer: $0) }, bits: bits)
    }

    @Test func `a full later attention slot is refused before any earlier slot or recurrent block changes`() throws {
        let template = try HybridModelFixture(order: .tiled)
        var fixture = HandBuiltModel(
            width: 16, heads: 2, keyValueHeads: 1, headDimension: 8, feedForward: 24,
            layers: 4, pairing: .halved, architecture: "qwen35", ropeDimension: 4,
            attentionOutputGate: true,
            hybrid: HybridLayout(linearAttention: try template.geometry, isLinear: [true, false, true, false]))
        for tensor in template.model.tensors where !tensor.name.hasPrefix("blk.1.") {
            fixture.set(tensor.name, shape: tensor.shape, values: tensor.values)
        }
        HybridModelFixture.addAttentionBlock(1, to: &fixture, seed: template.seed)
        let weights = try fixture.build()
        let model = try LanguageModel(
            weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend()]))
        let cache = try InMemoryKeyValueCache(
            shape: KeyValueCacheShape(
                architecture: weights.architecture, capacity: 1, storage: .none(.float32),
                eviction: .refuse, budgetBytes: 1 << 24))
        let plane = try TensorFixtures.float32([Float](repeating: 1, count: 8), shape: [8, 1])
        try cache.append(keys: plane, values: plane, layer: 1, tokenCount: 1)
        let before = try snapshot(cache)
        #expect(throws: EngineError.cacheCapacityExceeded(requested: 2, capacity: 1)) {
            _ = try model.forward(tokens: [7], positions: [0], cache: cache)
        }
        #expect(try snapshot(cache) == before)
    }

    @Test(
        arguments: [false, true],
        [(prefix: 0, policy: KeyValueCacheEviction.refuse), (1, .refuse), (0, .slidingWindow), (1, .slidingWindow)])
    func `a refused forward changes no earlier recurrent block and reset still regenerates`(
        lastPositionOnly: Bool, context: (prefix: Int, policy: KeyValueCacheEviction)
    ) throws {
        let prefixCount = context.prefix
        let weights = try HybridModelFixture(order: .tiled).model.build()
        let model = try LanguageModel(
            weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend()]))
        let shape = try KeyValueCacheShape(
            architecture: weights.architecture, capacity: context.policy == .refuse ? prefixCount + 1 : 1,
            storage: .none(.float32), eviction: context.policy, budgetBytes: 1 << 24)
        func makeCache() throws -> InMemoryKeyValueCache {
            try InMemoryKeyValueCache(shape: shape)
        }
        let cache = try makeCache()
        if prefixCount > 0 { _ = try model.forward(tokens: [3], positions: [0], cache: cache) }
        let before = try snapshot(cache)
        let requested = shape.capacity < 2 ? 2 : prefixCount + 2
        #expect(throws: EngineError.cacheCapacityExceeded(requested: requested, capacity: shape.capacity)) {
            if lastPositionOnly {
                _ = try model.logitsOfLastPosition(
                    tokens: [5, 7], positions: [prefixCount, prefixCount + 1], cache: cache)
            } else {
                _ = try model.forward(
                    tokens: [5, 7], positions: [prefixCount, prefixCount + 1], cache: cache)
            }
        }
        #expect(try snapshot(cache) == before)
        let fresh = try makeCache()
        let expected = try model.generate(prompt: [11], maximumTokens: 1, cache: fresh)
        if prefixCount == 0 {
            let retry = try model.generate(prompt: [11], maximumTokens: 1, cache: cache)
            #expect(retry.tokens == expected.tokens)
            #expect(try snapshot(cache) == snapshot(fresh))
        }
        cache.reset()
        let actual = try model.generate(prompt: [11], maximumTokens: 1, cache: cache)
        #expect(actual.tokens == expected.tokens)
        #expect(try snapshot(cache) == snapshot(fresh))
    }
}
