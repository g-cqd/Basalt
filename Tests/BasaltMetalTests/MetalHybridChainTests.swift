import BasaltBackends
import BasaltCore
import Foundation
import Testing

@testable import BasaltMetal

/// Chained decoding of a hybrid model, and the one thing a recurrent state changes about it: a stop token that
/// lands in the middle of a batch.
///
/// A key/value cache drops the positions past the stop and is exactly what it was. A delta-rule state has folded
/// every token of the batch into one matrix, so it cannot be cut back; the stream returns to the copy the batch
/// took before it started and replays the steps it keeps. What must hold is what a run that never batched leaves:
/// the same tokens, the same length, and the same state, bit for bit.
@Suite("Chained hybrid decoding")
struct MetalHybridChainTests {
    private struct Setup {
        let model: LanguageModel
        let shape: KeyValueCacheShape
        let vocabulary: Int
    }

    private func setup(
        backend: MetalBackend, hybrid: GraphFixtures.HybridShape, prompt: Int, capacity: Int = 96,
        eviction: KeyValueCacheEviction = .refuse
    ) async throws -> Setup? {
        let fixture = try GraphFixtures.hybrid(hybrid)
        let weights = try fixture.build()
        let dispatcher = BackendDispatcher(backends: [ReferenceBackend(), backend])
        let shape = try KeyValueCacheShape(
            architecture: fixture.architecture, capacity: capacity, storage: .none(.float32),
            eviction: eviction, budgetBytes: 1 << 26)
        let cache = try MetalKeyValueCache(shape: shape, on: backend)
        let model = try LanguageModel(weights: weights, dispatcher: dispatcher)
        let decoding = await model.preparingDecode(over: cache, chaining: 8)
        guard decoding.model.compiledDecoder?.chainedSteps == 8 else {
            Issue.record("the decode step did not chain: \(decoding.declined ?? "no reason")")
            return nil
        }
        let prefilled = await decoding.model.preparingPrefill(widths: [prompt], over: cache)
        guard prefilled.declined.isEmpty else {
            Issue.record("the prompt did not compile: \(prefilled.declined)")
            return nil
        }
        return Setup(
            model: prefilled.model, shape: shape, vocabulary: fixture.architecture.vocabularySize)
    }

    private func prompt(_ count: Int, seed: UInt64, vocabulary: Int) -> [Int] {
        var state = seed &* 0x9E37_79B9_7F4A_7C15
        return (0 ..< count)
            .map { _ in
                state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                return Int(state >> 40) % vocabulary
            }
    }

    private struct Outcome {
        let tokens: [Int]
        let length: Int
        let consumed: Int
        let evicted: Int
        let state: [[UInt32]]
        let reason: FinishReason?
    }

    private func run(
        _ setup: Setup, backend: MetalBackend, prompt: [Int], batch: Int, budget: Int,
        stop: Int?
    ) async throws -> Outcome {
        let cache = try MetalKeyValueCache(shape: setup.shape, on: backend)
        var options = GenerationOptions(
            maximumTokens: budget, stopTokens: stop.map { [$0] } ?? [])
        options.decodeBatch = batch
        options.prefillChunk = prompt.count
        let stream = try setup.model.stream(prompt: prompt, options: options, cache: cache)
        var produced: [Int] = []
        for try await token in stream { produced.append(token) }
        // Asked for after the run, through the accessor that reads the device back first.
        let store = try #require(cache.recurrentState)
        var state: [[UInt32]] = []
        for slot in 0 ..< store.shape.layerCount {
            store.withState(ofRecurrentLayer: slot) { convolution, delta in
                for tensor in [convolution, delta] {
                    state.append(
                        tensor.withSpan(of: Float.self) { span in
                            (0 ..< span.count).map { span[$0].bitPattern }
                        })
                }
            }
        }
        return Outcome(
            tokens: produced, length: cache.length(ofLayer: 0),
            consumed: store.consumedTokenCount, evicted: cache.evictedCount(ofLayer: 0), state: state,
            reason: stream.outcome.reason)
    }

    @Test
    func `a chained hybrid run emits what an unchained one does`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        guard let setup = try await setup(backend: backend, hybrid: .init(), prompt: 7)
        else { return }
        let prompt = prompt(7, seed: 1, vocabulary: setup.vocabulary)
        let one = try await run(
            setup, backend: backend, prompt: prompt, batch: 1, budget: 30, stop: nil)
        let eight = try await run(
            setup, backend: backend, prompt: prompt, batch: 8, budget: 30, stop: nil)
        #expect(one.tokens.count == 30)
        #expect(eight.tokens == one.tokens)
        #expect(eight.consumed == one.consumed)
        #expect(eight.state == one.state, "the state after a chained run differs from the unchained one's")
    }

    /// A stop token at every offset a batch of eight has, over several prompts: the first token of a run comes from
    /// the prefill and the next eight from the first batch, so a stop at generated index `j` falls at offset
    /// `(j - 1) % 8` of its batch.
    @Test
    func `a stop at every offset inside a batch leaves the unchained run's text and state`()
        async throws
    {
        guard let backend = MetalFixtures.backend() else { return }
        guard let setup = try await setup(backend: backend, hybrid: .init(), prompt: 7)
        else { return }
        var offsets: Set<Int> = []
        for seed in UInt64(1) ... 6 {
            let prompt = prompt(7, seed: seed, vocabulary: setup.vocabulary)
            let free = try await run(
                setup, backend: backend, prompt: prompt, batch: 1, budget: 40, stop: nil)
            for index in 1 ..< free.tokens.count {
                let stop = free.tokens[index]
                // Only a token whose first appearance is here: an earlier one would stop the run earlier.
                guard !free.tokens[..<index].contains(stop) else { continue }
                let one = try await run(
                    setup, backend: backend, prompt: prompt, batch: 1, budget: 40, stop: stop)
                let eight = try await run(
                    setup, backend: backend, prompt: prompt, batch: 8, budget: 40, stop: stop)
                #expect(one.tokens.count == index + 1, "the unchained run stops at the stop token")
                #expect(eight.tokens == one.tokens, "seed \(seed), stop at \(index)")
                #expect(eight.reason == one.reason)
                #expect(eight.length == one.length, "seed \(seed), stop at \(index)")
                #expect(eight.consumed == one.consumed, "seed \(seed), stop at \(index)")
                #expect(eight.state == one.state, "seed \(seed), stop at \(index): the state differs")
                offsets.insert((index - 1) % 8)
            }
        }
        #expect(offsets == Set(0 ..< 8), "offsets not exercised: \(Set(0 ..< 8).subtracting(offsets))")
    }

    /// A window that has to evict. A batch that evicted to make room would have overwritten what a stop token inside it
    /// needs back, so a batch is sized to the slots still free and the run falls to single steps once the window is
    /// full: tokens, resident length, evicted count and state all equal the unbatched run's.
    @Test
    func `a sliding window, full or filling, gives the unbatched run's tokens, window and state`()
        async throws
    {
        guard let backend = MetalFixtures.backend() else { return }
        guard
            let setup = try await setup(
                backend: backend, hybrid: .init(), prompt: 7, capacity: 12, eviction: .slidingWindow)
        else { return }
        for seed in UInt64(1) ... 4 {
            let prompt = prompt(7, seed: seed, vocabulary: setup.vocabulary)
            let free = try await run(
                setup, backend: backend, prompt: prompt, batch: 1, budget: 30, stop: nil)
            for stopIndex in [nil, 2, 5, 11, 20] as [Int?] {
                let stop = stopIndex.flatMap { index in
                    index < free.tokens.count && !free.tokens[..<index].contains(free.tokens[index])
                        ? free.tokens[index] : nil
                }
                let one = try await run(
                    setup, backend: backend, prompt: prompt, batch: 1, budget: 30, stop: stop)
                let eight = try await run(
                    setup, backend: backend, prompt: prompt, batch: 8, budget: 30, stop: stop)
                #expect(eight.tokens == one.tokens, "seed \(seed), stop \(stopIndex ?? -1)")
                #expect(eight.length == one.length, "seed \(seed), stop \(stopIndex ?? -1): window")
                #expect(eight.evicted == one.evicted, "seed \(seed), stop \(stopIndex ?? -1): evictions")
                #expect(eight.state == one.state, "seed \(seed), stop \(stopIndex ?? -1): state")
            }
        }
    }

    /// A state a failed submission left is refused by both paths, without the protocol's accessor answering `nil`: the
    /// compiled decode refuses to claim it, and the per-operation path refuses at its first attention block.
    @Test
    func `a lost state is refused by the compiled and the per-operation path alike`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        guard let setup = try await setup(backend: backend, hybrid: .init(), prompt: 7) else { return }
        let cache = try MetalKeyValueCache(shape: setup.shape, on: backend)
        let prompt = prompt(7, seed: 3, vocabulary: setup.vocabulary)
        _ = try setup.model.logitsOfLastPosition(
            tokens: prompt, positions: Array(0 ..< 7), cache: cache)
        cache.markRecurrentStateLost()
        #expect(cache.recurrentState != nil)
        #expect(throws: EngineError.self) {
            _ = try setup.model.logitsOfLastPosition(tokens: [1], positions: [7], cache: cache)
        }
        // Three tokens: no region was compiled for that width, so this is the per-operation path.
        #expect(throws: EngineError.self) {
            _ = try setup.model.logitsOfLastPosition(
                tokens: [1, 2, 3], positions: [7, 8, 9], cache: cache)
        }
        cache.reset()
        _ = try setup.model.logitsOfLastPosition(
            tokens: prompt, positions: Array(0 ..< 7), cache: cache)
    }
}

extension MetalHybridChainTests {
    /// A checkpoint saved, two tokens run, the checkpoint restored and one of the tokens run again: the state, the
    /// consumed count and the key/value length are what running that one token alone leaves.
    @Test
    func `a restored checkpoint continues as if the abandoned tokens never ran`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        guard let setup = try await setup(backend: backend, hybrid: .init(), prompt: 7) else { return }
        let prompt = prompt(7, seed: 5, vocabulary: setup.vocabulary)
        func state(_ cache: MetalKeyValueCache) throws -> [[UInt32]] {
            let store = try #require(cache.recurrentState)
            return (0 ..< store.shape.layerCount)
                .flatMap { slot in
                    store.withState(ofRecurrentLayer: slot) { convolution, delta in
                        [convolution, delta]
                            .map { tensor in
                                tensor.withSpan(of: Float.self) { span in (0 ..< span.count).map { span[$0].bitPattern }
                                }
                            }
                    }
                }
        }
        let straight = try MetalKeyValueCache(shape: setup.shape, on: backend)
        _ = try setup.model.logitsOfLastPosition(tokens: prompt, positions: Array(0 ..< 7), cache: straight)
        let expected = try setup.model.logitsOfLastPosition(tokens: [4], positions: [7], cache: straight)

        let detour = try MetalKeyValueCache(shape: setup.shape, on: backend)
        #expect(throws: EngineError.self) { try detour.restoreCheckpoint() }
        _ = try setup.model.logitsOfLastPosition(tokens: prompt, positions: Array(0 ..< 7), cache: detour)
        try detour.saveCheckpoint()
        _ = try setup.model.logitsOfLastPosition(tokens: [4], positions: [7], cache: detour)
        _ = try setup.model.logitsOfLastPosition(tokens: [9], positions: [8], cache: detour)
        try detour.restoreCheckpoint()
        let produced = try setup.model.logitsOfLastPosition(tokens: [4], positions: [7], cache: detour)

        #expect(produced == expected)
        #expect(detour.length(ofLayer: 0) == straight.length(ofLayer: 0))
        #expect(detour.recurrentState?.consumedTokenCount == straight.recurrentState?.consumedTokenCount)
        #expect(try state(detour) == state(straight))
        detour.reset()
        #expect(throws: EngineError.self) { try detour.restoreCheckpoint() }
    }
}
