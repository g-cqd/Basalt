import BasaltBackends
import BasaltFormats
import Foundation
import Testing

@testable import BasaltCore
@testable import BasaltMetal

/// One cache object, reset and reused by the same compiled model, against a cache made fresh for each run.
///
/// The compiled regions keep per-cache state across submissions (the recurrent planes, the checkpoint and the batch-start
/// copy), so reusing the allocation is the case a fresh cache cannot cover: a reset that missed any of it would show here as
/// different tokens, bits or continuation.
@Suite("Hybrid cache reset and reuse", .serialized)
struct MetalHybridResetTests {
    private static let checkpoint = "Qwen3.5-0.8B-Q8_0.gguf"
    private let prompt = Array(MetalHybridCheckpointTests.prompt.prefix(12))

    private struct Setup {
        let model: LanguageModel
        let backend: MetalBackend
        let shape: KeyValueCacheShape
    }

    /// A run's tokens, why it ended, the state it left, and the logits of one more step from there.
    private struct Outcome: Equatable {
        let tokens: [Int]
        let reason: FinishReason?
        let cache: CacheSnapshot
        let continuation: [UInt32]
    }

    private func setup() async throws -> Setup? {
        let url = MetalFixtures.models.appendingPathComponent(Self.checkpoint)
        try MetalFixtures.requireCheckpoint(url)
        guard let backend = MetalFixtures.backend() else { return nil }
        let weights = try ModelLoader(formats: [GGUFFormat.self]).load(at: url)
        let model = try LanguageModel(
            weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend(), backend]))
        let shape = try KeyValueCacheShape(
            architecture: weights.architecture, capacity: 64, storage: .none(.float16), eviction: .refuse,
            budgetBytes: 1 << 30)
        let probe = try MetalKeyValueCache(shape: shape, on: backend)
        let decoded = await model.preparingDecode(over: probe, chaining: 8)
        try #require(decoded.model.compiledDecoder?.chainedSteps == 8, "\(decoded.declined ?? "no reason")")
        let prepared = await decoded.model.preparingPrefill(widths: [prompt.count], over: probe)
        try #require(prepared.declined.isEmpty, "\(prepared.declined)")
        return Setup(model: prepared.model, backend: backend, shape: shape)
    }

    private func options() -> GenerationOptions {
        var options = GenerationOptions(maximumTokens: 17)
        options.prefillChunk = prompt.count
        options.decodeBatch = 8
        return options
    }

    /// `cancelAfter`: the delivered count at which the run cancels itself; `nil` runs to the budget. `continuing: false`
    /// returns nothing and reads nothing back: the snapshot and the extra step would each end the claim of the batch-start
    /// copy the run's last submission left.
    private func run(
        _ setup: Setup, on cache: MetalKeyValueCache, cancelAfter: Int? = nil, continuing: Bool = true
    ) async throws -> Outcome? {
        let stream = try setup.model.stream(prompt: prompt, options: options(), cache: cache)
        let task = Task { () throws -> [Int] in
            var produced: [Int] = []
            var iterator = stream.makeAsyncIterator()
            while let token = try await iterator.next() {
                produced.append(token)
                if produced.count == 2 {
                    #expect(iterator.batchTokens == 8, "the second token comes from a chained batch")
                }
                if produced.count == cancelAfter { unsafe withUnsafeCurrentTask { unsafe $0?.cancel() } }
            }
            return produced
        }
        let tokens = try await task.value
        guard continuing else { return nil }
        let left = try cache.snapshot()
        let last = try #require(tokens.last)
        let continuation = try setup.model
            .logitsOfLastPosition(tokens: [last], positions: [prompt.count + tokens.count - 1], cache: cache)
            .map(\.bitPattern)
        return Outcome(tokens: tokens, reason: stream.outcome.reason, cache: left, continuation: continuation)
    }

    @Test
    func `a reset cache regenerates a fresh cache's run after a full run and after a cancelled batch`() async throws {
        guard let setup = try await setup() else { return }
        let fresh = try #require(try await run(setup, on: MetalKeyValueCache(shape: setup.shape, on: setup.backend)))
        #expect(fresh.tokens.count == 17 && fresh.reason == .budgetReached)
        let freshCancelled = try #require(
            try await run(setup, on: MetalKeyValueCache(shape: setup.shape, on: setup.backend), cancelAfter: 3))
        #expect(freshCancelled.tokens == Array(fresh.tokens.prefix(3)) && freshCancelled.reason == .cancelled)

        let reused = try MetalKeyValueCache(shape: setup.shape, on: setup.backend)
        // Three tokens delivered from an eight-token batch: the cancelled prior leaves a batch-start copy behind.
        let priors: [Int?] = [nil, 3, 3, nil]
        for (index, prior) in priors.enumerated() {
            _ = try await run(setup, on: reused, cancelAfter: prior, continuing: false)
            // What a reset must drop besides the state itself: the full run's last batch leaves its start copy; after the
            // cancelled one a checkpoint is saved (saving claims the state, so it would end the copy's claim on its own).
            if prior == nil {
                #expect(reused.holdsBatchStartState)
            } else {
                try reused.saveCheckpoint()
            }
            reused.reset()
            #expect(!reused.holdsBatchStartState && reused.checkpointPosition == nil)
            #expect(try reused.snapshot() == MetalKeyValueCache(shape: setup.shape, on: setup.backend).snapshot())
            let again = try await run(setup, on: reused, cancelAfter: index % 2 == 0 ? nil : 3)
            #expect(
                again == (index % 2 == 0 ? fresh : freshCancelled),
                "after prior \(index) (\(prior.map(String.init) ?? "full"))")
            reused.reset()
        }
    }

    @Test
    func `a second generation without a reset is refused and changes nothing`() async throws {
        guard let setup = try await setup() else { return }
        for prior in [nil, 3] as [Int?] {
            let cache = try MetalKeyValueCache(shape: setup.shape, on: setup.backend)
            _ = try await run(setup, on: cache, cancelAfter: prior, continuing: false)
            let before = try cache.snapshot()
            #expect(throws: EngineError.cacheNotEmpty) {
                _ = try setup.model.stream(prompt: prompt, options: options(), cache: cache)
            }
            #expect(throws: EngineError.cacheNotEmpty) {
                _ = try setup.model.generate(prompt: prompt, maximumTokens: 1, cache: cache)
            }
            #expect(try cache.snapshot() == before)
        }
    }

    @Test
    func `mid-prefill cancellation leaves the cache non-empty until reset, and resets cleanly`() async throws {
        guard let setup = try await setup() else { return }
        let fresh = try #require(try await run(setup, on: MetalKeyValueCache(shape: setup.shape, on: setup.backend)))

        // Chunk width 2 over a multi-token prompt yields between chunks; cancel after chunk 1 mutates the cache.
        var chunked = options()
        chunked.prefillChunk = 2
        let cache = try MetalKeyValueCache(shape: setup.shape, on: setup.backend)
        let stream = try setup.model.stream(prompt: prompt, options: chunked, cache: cache)
        let runner = Task { () throws -> [Int] in
            var emitted: [Int] = []
            for try await token in stream { emitted.append(token) }
            return emitted
        }
        // Poll briefly until chunk 1 has written to layer 0 (or runner finishes), then cancel mid-prefill.
        var cancelledMidPrefill = false
        for _ in 0 ..< 5000 {
            let filled = cache.length(ofLayer: 0)
            if filled > 0 && filled < prompt.count {
                runner.cancel()
                cancelledMidPrefill = true
                break
            }
            await Task.yield()
        }
        if !cancelledMidPrefill { runner.cancel() }
        let partial = try await runner.value
        #expect(stream.outcome.reason == .cancelled)
        #expect(partial.count < 17)
        // Partially prefilled cache must refuse a fresh stream until reset.
        #expect(throws: EngineError.cacheNotEmpty) {
            _ = try setup.model.stream(prompt: prompt, options: options(), cache: cache)
        }
        cache.reset()
        #expect(try cache.snapshot() == MetalKeyValueCache(shape: setup.shape, on: setup.backend).snapshot())
        let regenerated = try #require(try await run(setup, on: cache))
        #expect(regenerated == fresh)
    }
}
