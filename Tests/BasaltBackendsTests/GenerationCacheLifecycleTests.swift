import BasaltBackends
import BasaltCore
import Testing

@Suite("Generation cache lifecycle")
struct GenerationCacheLifecycleTests {
    enum DirtyState: CaseIterable, Sendable {
        case attention, laterLayer, recurrent, evicted
    }

    private struct Snapshot: Equatable {
        let lengths: [Int]
        let evicted: [Int]
        let consumed: Int?
        let recurrent: [[UInt32]]
    }

    private func setup() throws -> (LanguageModel, InMemoryKeyValueCache) {
        let weights = try HybridModelFixture(order: .tiled).model.build()
        let dispatcher = BackendDispatcher(backends: [ReferenceBackend()])
        let model = try LanguageModel(weights: weights, dispatcher: dispatcher)
        let base = try KeyValueCacheShape(
            architecture: weights.architecture, capacity: 8, storage: .none(.float32),
            eviction: .slidingWindow, budgetBytes: 1 << 24)
        // An extra, unused slot proves freshness is checked beyond the first attention layer.
        let cache = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                layerCount: 2, keyValueHeadCount: base.keyValueHeadCount,
                headDimension: base.headDimension, capacity: base.capacity, storage: base.storage,
                eviction: base.eviction, recurrent: base.recurrent, budgetBytes: 1 << 24))
        return (model, cache)
    }

    private func dirty(_ cache: InMemoryKeyValueCache, with state: DirtyState) throws {
        if state == .recurrent {
            try #require(cache.recurrentState).advance(by: 1)
            return
        }
        let count = state == .evicted ? cache.shape.capacity + 1 : 1
        let width = cache.shape.keyValueHeadCount * cache.shape.headDimension
        let plane = try TensorFixtures.float32(
            [Float](repeating: 1, count: width), shape: [width, 1])
        for _ in 0 ..< count {
            try cache.append(keys: plane, values: plane, layer: state == .laterLayer ? 1 : 0, tokenCount: 1)
        }
        if state == .evicted {
            // Align recurrence before trimming, then isolate evicted-only history for the freshness assertion.
            let store = cache.recurrentState
            store?.advance(by: cache.evictedCount(ofLayer: 0))
            try cache.truncate(toLength: 0, layer: 0)
            store?.reset()
        }
    }

    private func snapshot(_ cache: InMemoryKeyValueCache) -> Snapshot {
        let store = cache.recurrentState
        let state: [[UInt32]] = (0 ..< (store?.shape.layerCount ?? 0))
            .flatMap { slot in
                store?
                    .withState(ofRecurrentLayer: slot) { convolution, delta in
                        [convolution, delta]
                            .map { tensor in
                                tensor.withSpan(of: Float.self) { span in
                                    (0 ..< span.count).map { span[$0].bitPattern }
                                }
                            }
                    } ?? []
            }
        return Snapshot(
            lengths: (0 ..< cache.shape.layerCount).map { cache.length(ofLayer: $0) },
            evicted: (0 ..< cache.shape.layerCount).map { cache.evictedCount(ofLayer: $0) },
            consumed: store?.consumedTokenCount, recurrent: state)
    }

    private func generate(
        _ model: LanguageModel, cache: InMemoryKeyValueCache, streamed: Bool
    ) async throws -> [Int] {
        let prompt = [3, 17, 5]
        if !streamed {
            return try model.generate(prompt: prompt, maximumTokens: 4, cache: cache).tokens
        }
        var tokens: [Int] = []
        for try await token in try model.stream(
            prompt: prompt, options: GenerationOptions(maximumTokens: 4), cache: cache)
        {
            tokens.append(token)
        }
        return tokens
    }

    @Test(arguments: DirtyState.allCases, [false, true])
    func `a new generation refuses existing sequence state without changing it`(
        state: DirtyState, streamed: Bool
    ) throws {
        let (model, cache) = try setup()
        try dirty(cache, with: state)
        let before = snapshot(cache)
        #expect(throws: EngineError.cacheNotEmpty) {
            if streamed {
                _ = try model.stream(prompt: [3], options: GenerationOptions(maximumTokens: 1), cache: cache)
            } else {
                _ = try model.generate(prompt: [3], maximumTokens: 1, cache: cache)
            }
        }
        #expect(snapshot(cache) == before)
    }

    @Test(arguments: [false, true])
    func `reset permits regeneration with a fresh caches tokens and state`(streamed: Bool) async throws {
        let (model, cache) = try setup()
        let expected = try await generate(model, cache: cache, streamed: streamed)
        let expectedState = snapshot(cache)
        cache.reset()
        let actual = try await generate(model, cache: cache, streamed: streamed)
        #expect(actual == expected)
        #expect(snapshot(cache) == expectedState)
    }

    @Test func `a delayed iterator refuses a cache used since stream construction`() async throws {
        let (model, cache) = try setup()
        let stream = try model.stream(
            prompt: [3], options: GenerationOptions(maximumTokens: 2), cache: cache)
        _ = try model.generate(prompt: [17], maximumTokens: 1, cache: cache)
        let before = snapshot(cache)
        var iterator = stream.makeAsyncIterator()
        await #expect(throws: EngineError.cacheNotEmpty) { try await iterator.next() }
        #expect(snapshot(cache) == before)
    }
}
