import BasaltBackends
import BasaltCore
import Testing

@testable import BasaltMetal

@Suite("Prepared model generalized host cache fallback")
struct MetalGeneralizedHostCacheTests {
    @Test func `prepared regions remain device only while generalized host caches use the exact host loop`()
        async throws
    {
        guard let backend = MetalFixtures.backend() else { return }
        var fixture = GraphFixtures(
            width: 16, heads: 2, keyValueHeads: 1, headDimension: 8,
            feedForward: 24, layers: 2)
        fixture.fill()
        let weights = try fixture.build()
        let model = try LanguageModel(
            weights: weights,
            dispatcher: BackendDispatcher(backends: [backend, ReferenceBackend()]))
        let deviceShape = try KeyValueCacheShape(
            architecture: weights.architecture, capacity: 32,
            storage: .none(.float32), budgetBytes: 1 << 20)
        let device = try MetalKeyValueCache(shape: deviceShape, on: backend)
        let decoded = await model.preparingDecode(over: device)
        try #require(decoded.model.compiledDecoder != nil)
        let prepared = await decoded.model.preparingPrefill(widths: [2], over: device)
        try #require(prepared.declined.isEmpty)
        try #require(prepared.model.compiledPrefills[2] != nil)
        #expect(throws: EngineError.shapeMismatch(expected: [0], actual: [1])) {
            try prepared.model.logitsOfLastPosition(tokens: [3], positions: [], cache: device)
        }
        #expect(device.length(ofLayer: 0) == 0)
        // Actual compiled execution is the control, not merely presence of an object.
        let control = try prepared.model.logitsOfLastPosition(tokens: [3], positions: [0], cache: device)
        #expect(control.count == weights.architecture.vocabularySize)

        let plan = try KeyValueCachePlan(
            architecture: weights.architecture, capacities: [16, 24],
            storage: .none(.float32), budgetBytes: 1 << 20)
        let cache = try HostKeyValueCache(plan: plan)
        let plain = try HostKeyValueCache(plan: plan)
        for (tokens, positions) in [([3, 5], [0, 1]), ([7], [2])] {
            let expected = try model.logitsOfLastPosition(tokens: tokens, positions: positions, cache: plain)
            let actual = try prepared.model.logitsOfLastPosition(tokens: tokens, positions: positions, cache: cache)
            #expect(actual.map(\.bitPattern) == expected.map(\.bitPattern))
        }
        #expect(cache.length(ofLayer: 0) == 3)
        #expect(cache.length(ofLayer: 1) == 3)

        // Chaining is genuinely available on the prepared decoder, but neither generalized nor
        // legacy host storage belongs to its device. Both must stream through ordinary forwards.
        try #require(prepared.model.compiledDecoder?.chainedSteps ?? 0 > 1)
        let legacy = try InMemoryKeyValueCache(shape: deviceShape)
        for host in [cache as any DecoderCache, legacy as any DecoderCache] {
            host.reset()
            plain.reset()
            let options = GenerationOptions(maximumTokens: 6, prefillChunk: 2, decodeBatch: 8)
            let expectedStream = try model.stream(prompt: [3, 5], options: options, cache: plain)
            var expected: [Int] = []
            for try await token in expectedStream { expected.append(token) }
            let actualStream = try prepared.model.stream(prompt: [3, 5], options: options, cache: host)
            var actual: [Int] = []
            for try await token in actualStream { actual.append(token) }
            #expect(actual == expected)
            #expect(actual.count == 6)
            #expect(actualStream.outcome.reason == expectedStream.outcome.reason)
            #expect(host.length(ofLayer: 0) == plain.length(ofLayer: 0))
            let expectedNext = try model.logitsOfLastPosition(tokens: [7], positions: [7], cache: plain)
            let actualNext = try prepared.model.logitsOfLastPosition(tokens: [7], positions: [7], cache: host)
            #expect(actualNext.map(\.bitPattern) == expectedNext.map(\.bitPattern))
        }
    }
}
