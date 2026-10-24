import BasaltBackends
import BasaltCore
import Testing

@Suite("Forward failure recovery")
struct ForwardFailureRecoveryTests {
    private func bits(_ cache: InMemoryKeyValueCache) throws -> [[UInt32]] {
        let store = try #require(cache.recurrentState)
        return try (0 ..< store.shape.layerCount)
            .flatMap { slot in
                try store.withState(ofRecurrentLayer: slot) { convolution, delta in
                    try [convolution, delta].map { try $0.toFloat32Array().map(\.bitPattern) }
                }
            }
    }

    @Test func `rejecting a bad token before any block leaves the state usable`() throws {
        let weights = try HybridModelFixture(order: .tiled).model.build()
        let model = try LanguageModel(
            weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend()]))
        let cache = try InMemoryKeyValueCache(
            shape: KeyValueCacheShape(architecture: weights.architecture, capacity: 8, budgetBytes: 1 << 24))
        let before = try bits(cache)
        #expect(throws: EngineError.shapeMismatch(expected: [32], actual: [32])) {
            _ = try model.forward(tokens: [32], positions: [0], cache: cache)
        }
        #expect(cache.recurrentState?.isIntact == true)
        #expect(try bits(cache) == before)
        _ = try model.generate(prompt: [3], maximumTokens: 1, cache: cache)
    }

    @Test(
        arguments: ["blk.0.ssm_out.weight", "blk.3.attn_q.weight", "output.weight"], [false, true])
    func `a late backend failure requires reset before any further inference`(
        tensor: String, lastPositionOnly: Bool
    ) throws {
        let weights = try HybridModelFixture(order: .tiled).model.build()
        let backend = FailingReferenceBackend(at: tensor)
        let model = try LanguageModel(weights: weights, dispatcher: BackendDispatcher(backends: [backend]))
        let shape = try KeyValueCacheShape(
            architecture: weights.architecture, capacity: 8, storage: .none(.float32),
            eviction: .refuse, budgetBytes: 1 << 24)
        let cache = try InMemoryKeyValueCache(shape: shape)
        let empty = try bits(cache)
        #expect(throws: FailingReferenceBackend.failure) {
            if lastPositionOnly {
                _ = try model.logitsOfLastPosition(tokens: [3], positions: [0], cache: cache)
            } else {
                _ = try model.forward(tokens: [3], positions: [0], cache: cache)
            }
        }
        let damaged = try bits(cache)
        #expect(cache.recurrentState?.isIntact == false)
        #expect(damaged != empty, "the injected failure must follow actual recurrent mutation")
        let calls = backend.matrixCalls
        #expect(throws: EngineError.cacheStateInvalid) {
            _ = try model.generate(prompt: [5], maximumTokens: 1, cache: cache)
        }
        #expect(throws: EngineError.cacheStateInvalid) {
            _ = try model.stream(prompt: [5], options: GenerationOptions(maximumTokens: 1), cache: cache)
        }
        #expect(throws: EngineError.cacheStateInvalid) {
            _ = try model.forward(tokens: [5], positions: [0], cache: cache)
        }
        #expect(throws: EngineError.cacheStateInvalid) {
            _ = try model.logitsOfLastPosition(tokens: [5], positions: [0], cache: cache)
        }
        #expect(backend.matrixCalls == calls)
        #expect(try bits(cache) == damaged)
        cache.reset()
        #expect(cache.recurrentState?.isIntact == true)
        let fresh = try InMemoryKeyValueCache(shape: shape)
        let expected = try model.generate(prompt: [5], maximumTokens: 3, cache: fresh)
        let actual = try model.generate(prompt: [5], maximumTokens: 3, cache: cache)
        #expect(actual.tokens == expected.tokens)
        #expect(try bits(cache) == bits(fresh))
        #expect(cache.recurrentState?.consumedTokenCount == fresh.recurrentState?.consumedTokenCount)
        #expect(cache.length(ofLayer: 0) == fresh.length(ofLayer: 0))
    }
}
