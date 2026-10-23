import BasaltBackends
import Foundation
import Testing

@testable import BasaltCore
@testable import BasaltMetal

/// Several decode steps in one submission, against the same steps one at a time.
///
/// **What has to be equal, and why it is identifiers and not logits.** Chaining
/// changes no arithmetic: the same 482 nodes run in the same order over the same
/// values, and the two things that move are *where* the argmax runs and *where*
/// the embedding row is gathered. Both are exact — the argmax compares the same
/// fp32 values with the same tie rule, and the gather runs the same decoder — so
/// the claim is equality of the tokens, at every step, over a batch long enough
/// that a step reading the step before it wrongly would show up.
///
/// **The failures this is built to catch are all "fluent but wrong".** A chained
/// step that read the previous step's rotation tables, or appended to the ring
/// slot the previous step used, or gathered the row the previous step gathered,
/// produces text — the wrong text. So the fixture runs long enough for the ring
/// to matter, at a batch width that does not divide the token count, and asserts
/// against a run of the same model that was never chained.
@Suite("Chained decode")
struct MetalDecodeChainTests {
    private struct Setup {
        let chained: LanguageModel
        let unchained: LanguageModel
        let shape: KeyValueCacheShape
        let backend: MetalBackend
        let vocabulary: Int
    }

    /// Two models over the same weights: one prepared to chain `steps` decode
    /// steps, one not prepared to chain at all.
    private func setup(
        backend: MetalBackend, steps: Int, capacity: Int = 96,
        pairing: RotaryPairing = .interleaved, eviction: KeyValueCacheEviction = .refuse
    ) async throws -> Setup? {
        var fixture = GraphFixtures(
            width: 36, heads: 6, keyValueHeads: 2, headDimension: 6, feedForward: 14,
            layers: 3, pairing: pairing)
        fixture.fill()
        let weights = try fixture.build()
        let dispatcher = BackendDispatcher(backends: [ReferenceBackend(), backend])
        let shape = try KeyValueCacheShape(
            architecture: fixture.architecture, capacity: capacity,
            storage: .none(.float32), eviction: eviction, budgetBytes: 1 << 24)

        func model(chaining: Int) async throws -> LanguageModel? {
            let cache = try MetalKeyValueCache(shape: shape, on: backend)
            let prepared = await (try LanguageModel(weights: weights, dispatcher: dispatcher))
                .preparingDecode(over: cache, chaining: chaining)
            guard prepared.model.compiledDecoder != nil else {
                Issue.record("the decode step did not compile: \(prepared.declined ?? "?")")
                return nil
            }
            if chaining > 1, prepared.model.compiledDecoder?.chainedSteps != chaining {
                Issue.record("the chain was declined: \(prepared.declined ?? "no reason")")
                return nil
            }
            return prepared.model
        }
        guard let chained = try await model(chaining: steps),
            let unchained = try await model(chaining: 1)
        else { return nil }
        return Setup(
            chained: chained, unchained: unchained, shape: shape, backend: backend,
            vocabulary: fixture.architecture.vocabularySize)
    }

    /// The identifiers a greedy generation emits, at a given batch width.
    private func generate(
        _ model: LanguageModel, prompt: [Int], tokens: Int, batch: Int, on backend: MetalBackend,
        shape: KeyValueCacheShape
    ) async throws -> [Int] {
        let cache = try MetalKeyValueCache(shape: shape, on: backend)
        var options = GenerationOptions(maximumTokens: tokens)
        options.decodeBatch = batch
        options.prefillChunk = prompt.count
        var produced: [Int] = []
        for try await token in try model.stream(prompt: prompt, options: options, cache: cache) {
            produced.append(token)
        }
        return produced
    }

    private func prompt(_ count: Int, vocabulary: Int) -> [Int] {
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        return (0 ..< count)
            .map { _ in
                state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                return Int(state >> 40) % vocabulary
            }
    }

    // MARK: - The gate

    /// **Eight steps against one, over twenty-nine tokens.** Twenty-nine is not a
    /// multiple of eight, so the last batch is short and the path that sizes one
    /// to the remaining budget is exercised rather than assumed.
    @Test(arguments: [2, 3, 8])
    func `a chained generation emits what a one-at-a-time generation emits`(
        steps: Int
    ) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        guard let setup = try await setup(backend: backend, steps: steps) else { return }
        let prompt = prompt(7, vocabulary: setup.vocabulary)
        let expected = try await generate(
            setup.unchained, prompt: prompt, tokens: 29, batch: 1, on: backend,
            shape: setup.shape)
        let produced = try await generate(
            setup.chained, prompt: prompt, tokens: 29, batch: steps, on: backend,
            shape: setup.shape)
        #expect(produced.count == 29)
        #expect(produced == expected)
    }

    /// The other rotary pairing, because the chain hands each step its own table
    /// offset and the two pairings index a table differently.
    @Test
    func `a chained generation matches on the halved rotary pairing too`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        guard let setup = try await setup(backend: backend, steps: 8, pairing: .halved)
        else { return }
        let prompt = prompt(5, vocabulary: setup.vocabulary)
        let expected = try await generate(
            setup.unchained, prompt: prompt, tokens: 24, batch: 1, on: backend,
            shape: setup.shape)
        let produced = try await generate(
            setup.chained, prompt: prompt, tokens: 24, batch: 8, on: backend,
            shape: setup.shape)
        #expect(produced == expected)
    }

    /// **A batch of one must be the batch of one.** The claim the whole change
    /// rests on is that nothing moves when chaining is off, and this is the
    /// narrower version of it: a model *prepared* to chain, asked for one step at
    /// a time, takes the old path and emits the old tokens.
    @Test
    func `asking for one step at a time takes the unchained path`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        guard let setup = try await setup(backend: backend, steps: 8) else { return }
        let prompt = prompt(6, vocabulary: setup.vocabulary)
        let expected = try await generate(
            setup.unchained, prompt: prompt, tokens: 20, batch: 1, on: backend,
            shape: setup.shape)
        let produced = try await generate(
            setup.chained, prompt: prompt, tokens: 20, batch: 1, on: backend,
            shape: setup.shape)
        #expect(produced == expected)
    }

    /// **A stop token inside a batch, which is the case the batch cannot see
    /// coming.** Everything after it was computed and appended to the cache; the
    /// run has to deliver exactly the tokens a one-at-a-time run would have, and
    /// leave the cache holding exactly what that run would have left.
    @Test
    func `a stop token inside a batch truncates the batch and the cache`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        guard let setup = try await setup(backend: backend, steps: 8) else { return }
        let prompt = prompt(6, vocabulary: setup.vocabulary)
        let free = try await generate(
            setup.unchained, prompt: prompt, tokens: 24, batch: 1, on: backend,
            shape: setup.shape)
        // A token the run really emits, taken from the middle of a batch rather
        // than at its edge, so the trim has something to remove.
        let stop = free[11]
        let expectedEnd = free.firstIndex(of: stop).map { $0 + 1 } ?? free.count

        func run(batch: Int) async throws -> (tokens: [Int], resident: Int, reason: FinishReason?) {
            let cache = try MetalKeyValueCache(shape: setup.shape, on: backend)
            var options = GenerationOptions(maximumTokens: 24, stopTokens: [stop])
            options.decodeBatch = batch
            options.prefillChunk = prompt.count
            let model = batch > 1 ? setup.chained : setup.unchained
            let stream = try model.stream(prompt: prompt, options: options, cache: cache)
            var produced: [Int] = []
            for try await token in stream { produced.append(token) }
            return (produced, cache.length(ofLayer: 0), stream.outcome.reason)
        }
        let one = try await run(batch: 1)
        let eight = try await run(batch: 8)
        #expect(one.tokens == Array(free.prefix(expectedEnd)))
        #expect(eight.tokens == one.tokens)
        #expect(eight.reason == one.reason)
        // The positions past the stop were computed and appended by the batch,
        // and must not still be there.
        #expect(eight.resident == one.resident)
    }

    /// A batch that would run past the budget is sized to the budget, and the
    /// run stops on the token the budget names rather than one after it.
    @Test(arguments: [1, 5, 8, 9, 17])
    func `a batch never emits more tokens than the budget allows`(tokens: Int) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        guard let setup = try await setup(backend: backend, steps: 8) else { return }
        let prompt = prompt(4, vocabulary: setup.vocabulary)
        let expected = try await generate(
            setup.unchained, prompt: prompt, tokens: tokens, batch: 1, on: backend,
            shape: setup.shape)
        let produced = try await generate(
            setup.chained, prompt: prompt, tokens: tokens, batch: 8, on: backend,
            shape: setup.shape)
        #expect(produced.count == tokens)
        #expect(produced == expected)
    }

    /// **Two generations on one region, each with its own cache.** The chain
    /// encodes the next batch's command buffer while the current one runs, and
    /// that buffer binds the *cache's* planes — so a second generation on a
    /// different cache must not commit what the first one stashed. The stash is
    /// keyed on cache identity for that reason, and this holds both caches
    /// alive across both runs so the identity comparison is what does the work:
    /// were the first cache allowed to die, its weak reference would discard
    /// the stash anyway and a dropped key would pass unnoticed.
    @Test
    func `a second generation on another cache does not inherit the first's encoding`()
        async throws
    {
        guard let backend = MetalFixtures.backend() else { return }
        guard let setup = try await setup(backend: backend, steps: 8) else { return }
        let prompts = [
            prompt(7, vocabulary: setup.vocabulary),
            prompt(9, vocabulary: setup.vocabulary)
        ]
        var expected: [[Int]] = []
        for prompt in prompts {
            expected.append(
                try await generate(
                    setup.unchained, prompt: prompt, tokens: 20, batch: 1, on: backend,
                    shape: setup.shape))
        }
        // Both caches created up front and held to the end.
        let caches = [
            try MetalKeyValueCache(shape: setup.shape, on: backend),
            try MetalKeyValueCache(shape: setup.shape, on: backend)
        ]
        for (index, prompt) in prompts.enumerated() {
            var options = GenerationOptions(maximumTokens: 20)
            options.decodeBatch = 8
            options.prefillChunk = prompt.count
            var produced: [Int] = []
            let stream = try setup.chained.stream(
                prompt: prompt, options: options, cache: caches[index])
            for try await token in stream { produced.append(token) }
            #expect(
                produced == expected[index],
                "generation \(index) diverged from its one-at-a-time reference")
        }
        withExtendedLifetime(caches) {}
    }

    /// A cache that will not evict must not be run past its end by a batch that
    /// was sized without looking.
    @Test
    func `a batch is sized to what the cache will still hold`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        // Room for the prompt and eleven more positions, against a batch of
        // eight: the second batch cannot run at its full width.
        guard let setup = try await setup(backend: backend, steps: 8, capacity: 17) else {
            return
        }
        let prompt = prompt(6, vocabulary: setup.vocabulary)
        let expected = try await generate(
            setup.unchained, prompt: prompt, tokens: 11, batch: 1, on: backend,
            shape: setup.shape)
        let produced = try await generate(
            setup.chained, prompt: prompt, tokens: 11, batch: 8, on: backend,
            shape: setup.shape)
        #expect(produced == expected)
    }

    /// **A stop inside a batch on a full sliding window.** A batch that ran past capacity evicted the oldest positions to
    /// make room, and dropping the positions after the stop cannot bring those back: the cache would end shorter than the
    /// unbatched run's, and a conversation continued on it would attend over less. A batch is therefore sized to the
    /// slots still free, so once the window is full the run decodes one step at a time.
    @Test
    func `a stop inside a batch on a sliding window leaves the unbatched run's window`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        guard let setup = try await setup(backend: backend, steps: 8, capacity: 10, eviction: .slidingWindow)
        else { return }
        let prompt = prompt(5, vocabulary: setup.vocabulary)
        let free = try await generate(
            setup.unchained, prompt: prompt, tokens: 24, batch: 1, on: backend, shape: setup.shape)
        for index in [3, 6, 9, 14] where !free[..<index].contains(free[index]) {
            func run(batch: Int) async throws -> (tokens: [Int], length: Int, evicted: Int) {
                let cache = try MetalKeyValueCache(shape: setup.shape, on: backend)
                var options = GenerationOptions(maximumTokens: 24, stopTokens: [free[index]])
                options.decodeBatch = batch
                options.prefillChunk = prompt.count
                let model = batch > 1 ? setup.chained : setup.unchained
                let stream = try model.stream(prompt: prompt, options: options, cache: cache)
                var produced: [Int] = []
                for try await token in stream { produced.append(token) }
                return (produced, cache.length(ofLayer: 0), cache.evictedCount(ofLayer: 0))
            }
            let one = try await run(batch: 1)
            let eight = try await run(batch: 8)
            #expect(eight.tokens == one.tokens, "stop at \(index)")
            #expect(eight.length == one.length, "stop at \(index): the window")
            #expect(eight.evicted == one.evicted, "stop at \(index): what was evicted")
        }
    }
}
