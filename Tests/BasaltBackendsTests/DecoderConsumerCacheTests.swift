import BasaltBackends
import BasaltCore
import BasaltFormats
import Testing

@Suite("Generalized host decoder cache consumers")
struct DecoderConsumerCacheTests {
    private func denseWeights() throws -> ModelWeights {
        var fixture = HandBuiltModel(
            width: 16, heads: 2, keyValueHeads: 1, headDimension: 8,
            feedForward: 24, layers: 2)
        for layer in 0 ..< 2 { fixture.addBlock(layer, seed: UInt64(7 + layer)) }
        fixture.set(
            "token_embd.weight", shape: [16, 32],
            values: TensorFixtures.values(count: 512, seed: 71, scale: 0.6))
        fixture.set("output_norm.weight", shape: [16], values: Array(repeating: 1, count: 16))
        fixture.set(
            "output.weight", shape: [16, 32],
            values: TensorFixtures.values(count: 512, seed: 72, scale: 0.5))
        return try fixture.build()
    }

    private func model(_ weights: ModelWeights) throws -> LanguageModel {
        try LanguageModel(weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend()]))
    }

    private func recurrent(_ architecture: ArchitectureMetadata) -> RecurrentStateShape? {
        guard let hybrid = architecture.hybrid else { return nil }
        return RecurrentStateShape(
            geometry: hybrid.linearAttention,
            layerCount: architecture.layerCount - architecture.attentionLayerCount())
    }

    private func host(_ architecture: ArchitectureMetadata, capacities: [Int]) throws -> HostKeyValueCache {
        let plan = try KeyValueCachePlan(
            architecture: architecture, capacities: capacities,
            storage: .none(.float32), budgetBytes: 1 << 24)
        return try HostKeyValueCache(plan: plan, recurrent: recurrent(architecture))
    }

    private func legacy(_ architecture: ArchitectureMetadata, capacity: Int) throws -> InMemoryKeyValueCache {
        try InMemoryKeyValueCache(
            shape: KeyValueCacheShape(
                architecture: architecture,
                capacity: capacity, storage: .none(.float32), budgetBytes: 1 << 24))
    }

    private func stateBits(_ cache: some DecoderCache) throws -> [[UInt32]] {
        var result: [[UInt32]] = []
        for layer in 0 ..< cache.layerCount {
            let geometry = try cache.layerShape(at: layer)
            for head in 0 ..< geometry.keyValueHeadCount {
                for plane in [KeyValuePlane.keys, .values] {
                    let dimension = plane == .keys ? geometry.keyDimension : geometry.valueDimension
                    var tensor = MutableTensor(
                        dataType: .float32,
                        shape: try TensorShape([cache.length(ofLayer: layer) * dimension]))
                    try cache.read(plane, layer: layer, head: head, into: &tensor)
                    result.append(try tensor.toFloat32Array().map(\.bitPattern))
                }
            }
        }
        if let store = cache.recurrentState {
            for layer in 0 ..< store.shape.layerCount {
                store.withState(ofRecurrentLayer: layer) { convolution, delta in
                    for tensor in [convolution, delta] {
                        result.append(
                            tensor.withSpan(of: Float.self) { values in
                                (0 ..< values.count).map { values[$0].bitPattern }
                            })
                    }
                }
            }
        }
        return result
    }

    private func streamed(
        _ model: LanguageModel, cache: any DecoderCache, prompt: [Int] = [1, 2]
    ) async throws -> ([Int], FinishReason?) {
        let stream = try model.stream(
            prompt: prompt,
            options: GenerationOptions(
                maximumTokens: 4, policy: .configured(SamplingConfiguration(temperature: 0.9, topK: 8)),
                seed: 103, prefillChunk: 1), cache: cache)
        var tokens: [Int] = []
        for try await token in stream { tokens.append(token) }
        return (tokens, stream.outcome.reason)
    }

    @Test(arguments: [false, true])
    func `generalized streaming preserves sampled tokens state and reset reuse`(hybrid: Bool) async throws {
        let weights = try hybrid ? HybridModelFixture(order: .tiled).model.build() : denseWeights()
        let model = try model(weights)
        let control = try legacy(weights.architecture, capacity: 8)
        let cache = try host(weights.architecture, capacities: (0 ..< weights.architecture.layerCount).map { 8 + $0 })
        let expected = try await streamed(model, cache: control)
        let actual = try await streamed(model, cache: cache)
        #expect(actual.0.count == 4)
        #expect(actual.0 == expected.0)
        #expect(actual.1 == expected.1)
        #expect(actual.1 == .budgetReached)
        #expect(try stateBits(cache) == stateBits(control))
        cache.reset()
        let repeated = try await streamed(model, cache: cache)
        #expect(repeated.0 == expected.0)
        #expect(repeated.1 == expected.1)
        #expect(try stateBits(cache) == stateBits(control))
    }

    @Test func `a generalized stream checks freshness again at delayed iteration`() async throws {
        let weights = try denseWeights()
        let model = try model(weights)
        let cache = try host(weights.architecture, capacities: [8, 10])
        let stream = try model.stream(prompt: [1], options: GenerationOptions(maximumTokens: 2), cache: cache)
        _ = try model.generate(prompt: [2], maximumTokens: 1, cache: cache)
        let before = try stateBits(cache)
        var iterator = stream.makeAsyncIterator()
        await #expect(throws: EngineError.cacheNotEmpty) { try await iterator.next() }
        #expect(try stateBits(cache) == before)
        #expect(stream.outcome.reason == nil)
    }

    @Test func `a later refusing slot rejects the entire streamed prompt before mutation`() throws {
        let weights = try denseWeights()
        let model = try model(weights)
        let cache = try host(weights.architecture, capacities: [8, 1])
        let before = try stateBits(cache)
        #expect(throws: EngineError.cacheCapacityExceeded(requested: 2, capacity: 1)) {
            try model.stream(
                prompt: [1, 2], options: GenerationOptions(maximumTokens: 2, prefillChunk: 1), cache: cache)
        }
        #expect(try stateBits(cache) == before)
    }

    @Test func `cancelling a generalized stream retains delivered history without more computation`() async throws {
        let weights = try HybridModelFixture(order: .tiled).model.build()
        let model = try model(weights)
        let cache = try host(weights.architecture, capacities: [8, 9, 10, 11])
        let stream = try model.stream(prompt: [1, 2], options: GenerationOptions(maximumTokens: 4), cache: cache)
        try await withThrowingTaskGroup(of: Void.self) { group in
            group.addTask {
                var iterator = stream.makeAsyncIterator()
                #expect(try await iterator.next() != nil)
                let before = try stateBits(cache)
                unsafe withUnsafeCurrentTask { unsafe $0?.cancel() }
                #expect(try await iterator.next() == nil)
                #expect(try stateBits(cache) == before)
                #expect(cache.recurrentState?.isIntact == true)
                #expect(stream.outcome.reason == .cancelled)
            }
            try await group.waitForAll()
        }
        cache.reset()
        let control = try legacy(weights.architecture, capacity: 8)
        let expected = try await streamed(model, cache: control)
        let actual = try await streamed(model, cache: cache)
        #expect(actual.0 == expected.0)
        #expect(try stateBits(cache) == stateBits(control))
    }

    @Test func `uniform rolling host streams keep chunked prompts longer than their capacity`() async throws {
        let weights = try denseWeights()
        let model = try model(weights)
        let plan = try KeyValueCachePlan(
            architecture: weights.architecture, capacities: [2, 2], storage: .none(.float32), budgetBytes: 1 << 16)
        let cache = try HostKeyValueCache(plan: plan, evictions: [.slidingWindow, .slidingWindow])
        let control = try InMemoryKeyValueCache(
            shape: KeyValueCacheShape(
                architecture: weights.architecture, capacity: 2, storage: .none(.float32),
                eviction: .slidingWindow, budgetBytes: 1 << 16))
        let expected = try await streamed(model, cache: control, prompt: [1, 2, 3])
        let actual = try await streamed(model, cache: cache, prompt: [1, 2, 3])
        #expect(actual.0 == expected.0)
        #expect(actual.1 == expected.1)
        #expect(try stateBits(cache) == stateBits(control))
        #expect(cache.evictedCount(ofLayer: 0) == control.evictedCount(ofLayer: 0))
    }

    @Test func `a real small checkpoint generates the same complete output through both host cache contracts`() throws {
        let path = try ModelFixtures.require(ModelFixtures.gguf("f16"), "run the fixture download")
        let weights = try GGUFFormat.load(at: path)
        let model = try model(weights)
        let control = try legacy(weights.architecture, capacity: 4)
        let cache = try host(
            weights.architecture,
            capacities: (0 ..< weights.architecture.layerCount).map { 4 + $0 % 2 })
        let expected = try model.generate(prompt: [1, 2], maximumTokens: 3, cache: control)
        let actual = try model.generate(prompt: [1, 2], maximumTokens: 3, cache: cache)
        #expect(actual.tokens.count == 3)
        #expect(actual.tokens == expected.tokens)
        #expect(actual.forwardCount == expected.forwardCount)
        #expect(try stateBits(cache) == stateBits(control))
    }

    @Test func `a truncated model needs only the attention slots it actually executes`() throws {
        let model = try LanguageModel(
            weights: denseWeights(), dispatcher: BackendDispatcher(backends: [ReferenceBackend()]), layerCount: 1)
        let storage = QuantisationScheme.none(.float32)
        let geometry = try KeyValueLayerShape(
            keyValueHeadCount: 1, keyDimension: 8, valueDimension: 8, capacity: 4)
        let cache = try HostKeyValueCache(
            plan: KeyValueCachePlan(
                layers: [geometry], storage: storage, budgetBytes: 1 << 16))
        let control = try InMemoryKeyValueCache(
            shape: KeyValueCacheShape(
                layerCount: 1, keyValueHeadCount: 1, headDimension: 8, capacity: 4,
                storage: storage, budgetBytes: 1 << 16))
        let expected = try model.forward(tokens: [1, 2], positions: [0, 1], cache: control).toFloat32Array()
        let actual = try model.forward(tokens: [1, 2], positions: [0, 1], cache: cache).toFloat32Array()
        #expect(actual.map(\.bitPattern) == expected.map(\.bitPattern))
        #expect(try stateBits(cache) == stateBits(control))
    }

    @Test func `different refusing capacities preserve every dense logit and cache value bit`() throws {
        let weights = try denseWeights()
        let model = try model(weights)
        let control = try legacy(weights.architecture, capacity: 8)
        let cache = try host(weights.architecture, capacities: [8, 12])
        for (tokens, positions) in [([3, 17, 5], [0, 1, 2]), ([11], [3]), ([7], [4])] {
            let expected = try model.forward(tokens: tokens, positions: positions, cache: control).toFloat32Array()
            let actual = try model.forward(tokens: tokens, positions: positions, cache: cache).toFloat32Array()
            #expect(actual.map(\.bitPattern) == expected.map(\.bitPattern))
            #expect(try stateBits(cache) == stateBits(control))
        }
    }

    @Test func `greedy generation and reset reuse work through the generalized host contract`() throws {
        let weights = try denseWeights()
        let model = try model(weights)
        let control = try legacy(weights.architecture, capacity: 8)
        let cache = try host(weights.architecture, capacities: [8, 12])
        let expected = try model.generate(prompt: [3, 17, 5], maximumTokens: 6, cache: control)
        let actual = try model.generate(prompt: [3, 17, 5], maximumTokens: 6, cache: cache)
        #expect(actual.tokens == expected.tokens)
        #expect(actual.forwardCount == expected.forwardCount)
        #expect(try stateBits(cache) == stateBits(control))
        #expect(throws: EngineError.cacheNotEmpty) {
            try model.generate(prompt: [3], maximumTokens: 1, cache: cache)
        }
        cache.reset()
        let reused = try model.generate(prompt: [3, 17, 5], maximumTokens: 6, cache: cache)
        #expect(reused.tokens == expected.tokens)
        #expect(try stateBits(cache) == stateBits(control))
    }

    @Test func `hybrid host forward preserves recurrence and attention exactly`() throws {
        let weights = try HybridModelFixture(order: .tiled).model.build()
        let model = try model(weights)
        let control = try legacy(weights.architecture, capacity: 8)
        let cache = try host(weights.architecture, capacities: Array(repeating: 8, count: 4))
        for (tokens, positions) in [([3, 17, 5], [0, 1, 2]), ([11], [3])] {
            let expected = try model.logitsOfLastPosition(tokens: tokens, positions: positions, cache: control)
            let actual = try model.logitsOfLastPosition(tokens: tokens, positions: positions, cache: cache)
            #expect(actual.map(\.bitPattern) == expected.map(\.bitPattern))
            #expect(try stateBits(cache) == stateBits(control))
            #expect(cache.recurrentState?.consumedTokenCount == control.recurrentState?.consumedTokenCount)
        }
    }

    @Test func `a later attention geometry mismatch refuses before any earlier recurrence changes`() throws {
        let weights = try HybridModelFixture(order: .tiled).model.build()
        let model = try model(weights)
        let shape = try #require(recurrent(weights.architecture))
        let layer = try KeyValueLayerShape(keyValueHeadCount: 2, keyDimension: 8, valueDimension: 8, capacity: 8)
        let plan = try KeyValueCachePlan(
            layers: [layer], storage: .none(.float32),
            recurrentByteCount: shape.byteCount, budgetBytes: 1 << 24)
        let cache = try HostKeyValueCache(plan: plan, recurrent: shape)
        let before = try stateBits(cache)
        #expect(throws: EngineError.self) { try model.forward(tokens: [3], positions: [0], cache: cache) }
        #expect(try stateBits(cache) == before)
        #expect(cache.length(ofLayer: 0) == 0)
        #expect(cache.recurrentState?.consumedTokenCount == 0)
        #expect(cache.recurrentState?.isIntact == true)
    }

    @Test func `recurrent geometry is checked before a host forward mutates anything`() throws {
        let weights = try HybridModelFixture(order: .tiled).model.build()
        let model = try model(weights)
        let correct = try #require(recurrent(weights.architecture))
        let geometry = correct.geometry
        let wrong = try LinearAttentionGeometry(
            convolutionWidth: geometry.convolutionWidth + 1,
            keyHeadCount: geometry.keyHeadCount, valueHeadCount: geometry.valueHeadCount,
            keyHeadDimension: geometry.keyHeadDimension, valueHeadDimension: geometry.valueHeadDimension,
            valueHeadOrder: geometry.valueHeadOrder)
        let shape = RecurrentStateShape(geometry: wrong, layerCount: correct.layerCount)
        let layer = try KeyValueLayerShape(keyValueHeadCount: 1, keyDimension: 8, valueDimension: 8, capacity: 8)
        let plan = try KeyValueCachePlan(
            layers: [layer], storage: .none(.float32),
            recurrentByteCount: shape.byteCount, budgetBytes: 1 << 24)
        let cache = try HostKeyValueCache(plan: plan, recurrent: shape)
        let before = try stateBits(cache)
        #expect(throws: EngineError.self) { try model.forward(tokens: [3], positions: [0], cache: cache) }
        #expect(try stateBits(cache) == before)
        #expect(cache.recurrentState?.isIntact == true)
    }

    @Test func `heterogeneous rolling retention is refused rather than sold as a local mask`() throws {
        let weights = try denseWeights()
        let model = try model(weights)
        let plan = try KeyValueCachePlan(
            architecture: weights.architecture, capacities: [8, 12],
            storage: .none(.float32), budgetBytes: 4096)
        let cache = try HostKeyValueCache(plan: plan, evictions: [.slidingWindow, .refuse])
        do {
            _ = try model.forward(tokens: [3], positions: [0], cache: cache)
            Issue.record("heterogeneous rolling cache silently changed a uniform decoder's attention")
        } catch {
            guard case EngineError.unsupportedArchitecture(let feature, _) = error else {
                Issue.record("unexpected refusal: \(error)")
                return
            }
            #expect(feature == "per-layer attention retention")
        }
        #expect(cache.length(ofLayer: 0) == 0)
        #expect(cache.length(ofLayer: 1) == 0)
    }

    @Test func `a smaller later refusing slot is preflighted before earlier recurrence or KV mutation`() throws {
        let weights = try denseWeights()
        let model = try model(weights)
        let cache = try host(weights.architecture, capacities: [4, 1])
        #expect(throws: EngineError.cacheCapacityExceeded(requested: 2, capacity: 1)) {
            try model.logitsOfLastPosition(tokens: [3, 17], positions: [0, 1], cache: cache)
        }
        #expect(cache.length(ofLayer: 0) == 0)
        #expect(cache.length(ofLayer: 1) == 0)
    }
}
