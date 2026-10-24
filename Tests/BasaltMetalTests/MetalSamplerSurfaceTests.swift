import BasaltBackends
import BasaltCore
import Testing

@testable import BasaltMetal

/// A logit bias and a DRY penalty are applied on the host, to the row the device returned. A chained decode batch picks its tokens
/// on the device before the host sees any row, so it must stand down when either is active, or a ban would be ignored.
@Suite("Metal sampler surface")
struct MetalSamplerSurfaceTests {
    private let prompt = [3, 17, 5, 11, 2, 23, 7]

    private func setup() async throws -> (model: LanguageModel, backend: MetalBackend, shape: KeyValueCacheShape)? {
        guard let backend = MetalFixtures.backend() else { return nil }
        var fixture = GraphFixtures(
            width: 16, heads: 2, keyValueHeads: 1, headDimension: 8, feedForward: 24, layers: 3, vocabulary: 32)
        fixture.fill()
        let weights = try fixture.build()
        let shape = try KeyValueCacheShape(
            architecture: weights.architecture, capacity: 64, storage: .none(.float32), eviction: .refuse,
            budgetBytes: 1 << 24)
        let cache = try MetalKeyValueCache(shape: shape, on: backend)
        let model = try LanguageModel(
            weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend(), backend]))
        let decoded = await model.preparingDecode(over: cache, chaining: 8)
        try #require(decoded.model.compiledDecoder?.chainedSteps == 8)
        let prepared = await decoded.model.preparingPrefill(widths: [prompt.count], over: cache)
        try #require(prepared.declined.isEmpty)
        return (prepared.model, backend, shape)
    }

    /// The tokens, and the most any one `next()` produced in a single submission.
    private func run(
        _ setup: (model: LanguageModel, backend: MetalBackend, shape: KeyValueCacheShape), options: GenerationOptions
    ) async throws -> (tokens: [Int], widestBatch: Int) {
        let cache = try MetalKeyValueCache(shape: setup.shape, on: setup.backend)
        var options = options
        options.prefillChunk = prompt.count
        options.decodeBatch = 8
        var iterator = try setup.model.stream(prompt: prompt, options: options, cache: cache).makeAsyncIterator()
        var tokens: [Int] = []
        var widest = 0
        while let token = try await iterator.next() {
            tokens.append(token)
            widest = max(widest, iterator.batchTokens)
        }
        return (tokens, widest)
    }

    @Test func `a bias or DRY keeps decode off the device's chained argmax, and a ban holds`() async throws {
        guard let setup = try await setup() else { return }
        let free = try await run(setup, options: GenerationOptions(maximumTokens: 12))
        #expect(free.tokens.count == 12)
        #expect(free.widestBatch > 1, "the control must chain, or this test says nothing about the gate")

        let banned = try await run(
            setup,
            options: GenerationOptions(maximumTokens: 12, logitBias: LogitBias([free.tokens[0]: -.infinity])))
        #expect(banned.tokens.count == 12)
        #expect(!banned.tokens.contains(free.tokens[0]))
        #expect(banned.widestBatch <= 1)

        let dry = try await run(
            setup,
            options: GenerationOptions(maximumTokens: 12, dry: DRYPenalty(multiplier: 1, base: 2, allowedLength: 2)))
        #expect(dry.widestBatch <= 1)
    }

    @Test func `inactive options leave chaining and the tokens exactly as they were`() async throws {
        guard let setup = try await setup() else { return }
        let free = try await run(setup, options: GenerationOptions(maximumTokens: 12))
        let inert = try await run(
            setup,
            options: GenerationOptions(maximumTokens: 12, logitBias: LogitBias([:]), dry: DRYPenalty(multiplier: 0)))
        #expect(inert.tokens == free.tokens)
        #expect(inert.widestBatch == free.widestBatch)
    }
}
