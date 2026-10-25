import BasaltBackends
import BasaltCore
import Synchronization
import Testing

@testable import BasaltMetal

@Suite("Chained cancellation state")
struct MetalChainCancellationTests {
    private let prompt = [3, 17, 5, 11, 2, 23, 7]

    private final class TrackingConstraint: DecodingConstraint {
        let advanced = Mutex<[Int]>([])
        var isComplete: Bool { false }
        var invariantlyForbidden: Set<Int>? { [] }
        func mask(_ logits: inout [Float]) {}
        func advance(to token: Int) { advanced.withLock { $0.append(token) } }
    }

    private struct Setup {
        let model: LanguageModel
        let backend: MetalBackend
        let shape: KeyValueCacheShape
    }

    private struct Outcome: Equatable {
        let tokens: [Int]
        let reason: FinishReason?
        let advanced: [Int]
        let lengths: [Int]
        let evicted: [Int]
        let consumed: Int?
        let state: [[UInt32]]
        let continuation: [UInt32]
    }

    private func setup(hybrid: Bool, sliding: Bool = false, extraSlots: Int = 0) async throws -> Setup? {
        guard let backend = MetalFixtures.backend() else { return nil }
        var fixture: GraphFixtures
        if hybrid {
            fixture = try GraphFixtures.hybrid(.init())
        } else {
            fixture = GraphFixtures(
                width: 16, heads: 2, keyValueHeads: 1, headDimension: 8, feedForward: 24,
                layers: 3, vocabulary: 32)
            fixture.fill()
        }
        let weights = try fixture.build()
        let base = try KeyValueCacheShape(
            architecture: weights.architecture, capacity: sliding ? 12 : 64,
            storage: .none(.float32), eviction: sliding ? .slidingWindow : .refuse,
            budgetBytes: 1 << 24)
        let shape = try KeyValueCacheShape(
            layerCount: base.layerCount + extraSlots, keyValueHeadCount: base.keyValueHeadCount,
            headDimension: base.headDimension, capacity: base.capacity, storage: base.storage,
            eviction: base.eviction, recurrent: base.recurrent, budgetBytes: 1 << 24)
        let cache = try MetalKeyValueCache(shape: shape, on: backend)
        let model = try LanguageModel(
            weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend(), backend]))
        let decoded = await model.preparingDecode(over: cache, chaining: 8)
        try #require(decoded.model.compiledDecoder?.chainedSteps == 8)
        let prepared = await decoded.model.preparingPrefill(widths: [prompt.count], over: cache)
        try #require(prepared.declined.isEmpty)
        return Setup(model: prepared.model, backend: backend, shape: shape)
    }

    private func state(_ cache: MetalKeyValueCache) throws -> [[UInt32]] {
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
        if let store = cache.recurrentState {
            for slot in 0 ..< store.shape.layerCount {
                store.withState(ofRecurrentLayer: slot) { convolution, delta in
                    for tensor in [convolution, delta] {
                        bits.append(
                            tensor.withSpan(of: Float.self) { span in
                                (0 ..< span.count).map { span[$0].bitPattern }
                            })
                    }
                }
            }
        }
        return bits
    }

    private func run(
        _ setup: Setup, batch: Int, cancelAfter: Int, stopSequence: [Int] = []
    ) async throws -> Outcome {
        let cache = try MetalKeyValueCache(shape: setup.shape, on: setup.backend)
        var options = GenerationOptions(maximumTokens: 24)
        options.prefillChunk = prompt.count
        options.decodeBatch = batch
        options.stopSequences = stopSequence.isEmpty ? [] : [stopSequence]
        let constraint = TrackingConstraint()
        let stream = try setup.model.stream(
            prompt: prompt, options: options, cache: cache, constraint: constraint)
        let task = Task { () throws -> [Int] in
            var produced: [Int] = []
            var iterator = stream.makeAsyncIterator()
            if cancelAfter == 0 { unsafe withUnsafeCurrentTask { unsafe $0?.cancel() } }
            while let token = try await iterator.next() {
                produced.append(token)
                if produced.count == 2, batch > 1 {
                    #expect(iterator.batchTokens > 1, "the test must exercise a chained submission")
                }
                if produced.count == cancelAfter {
                    unsafe withUnsafeCurrentTask { unsafe $0?.cancel() }
                }
            }
            return produced
        }
        let tokens = try await task.value
        let bits = try state(cache)
        let lengths = (0 ..< cache.shape.layerCount).map { cache.length(ofLayer: $0) }
        let evicted = (0 ..< cache.shape.layerCount).map { cache.evictedCount(ofLayer: $0) }
        let consumed = cache.recurrentState?.consumedTokenCount
        // Continue outside the cancelled task: metadata equality alone cannot prove the cached values are usable.
        let continuation: [UInt32]
        if let last = tokens.last {
            continuation = try setup.model
                .logitsOfLastPosition(
                    tokens: [last], positions: [prompt.count + tokens.count - 1], cache: cache
                )
                .map(\.bitPattern)
        } else {
            continuation = []
        }
        return Outcome(
            tokens: tokens, reason: stream.outcome.reason, advanced: constraint.advanced.withLock { $0 },
            lengths: lengths, evicted: evicted,
            consumed: consumed, state: bits, continuation: continuation)
    }

    @Test(arguments: [false, true])
    func `unused attention slots stay untouched during cancellation and buffered stops`(hybrid: Bool) async throws {
        guard let setup = try await setup(hybrid: hybrid, extraSlots: 2) else { return }
        let free = try await run(setup, batch: 1, cancelAfter: -1)
        let sequence = Array(free.tokens.prefix(6))
        try #require(sequence.count == 6)
        for count in [2, 6] {
            let one = try await run(setup, batch: 1, cancelAfter: count, stopSequence: sequence)
            let eight = try await run(setup, batch: 8, cancelAfter: count, stopSequence: sequence)
            #expect(one.tokens.count == count)
            #expect(one.reason == (count == 6 ? .stopSequence(sequence) : .cancelled))
            #expect(eight == one)
            #expect(Array(eight.lengths.suffix(2)) == [0, 0])
            #expect(Array(eight.evicted.suffix(2)) == [0, 0])
        }
    }

    @Test(arguments: [false, true], [false, true])
    func `cancellation at every batch offset leaves single step tokens state and continuation`(
        hybrid: Bool, sliding: Bool
    ) async throws {
        guard let setup = try await setup(hybrid: hybrid, sliding: sliding) else { return }
        // Before prefill, after prefill, every offset of the first batch, and inside the second batch.
        for count in 0 ... 10 {
            let one = try await run(setup, batch: 1, cancelAfter: count)
            let eight = try await run(setup, batch: 8, cancelAfter: count)
            #expect(one.tokens.count == count)
            #expect(one.reason == .cancelled)
            #expect(one.advanced == one.tokens)
            #expect(eight == one, "hybrid \(hybrid), sliding \(sliding), delivered \(count)")
        }
    }

    @Test(arguments: [false, true])
    func `cancellation before a buffered stop sequence leaves no undelivered state`(hybrid: Bool) async throws {
        guard let setup = try await setup(hybrid: hybrid) else { return }
        let free = try await run(setup, batch: 1, cancelAfter: -1)
        let sequence = Array(free.tokens.prefix(6))
        try #require(sequence.count == 6)
        for count in 2 ... 6 {
            let one = try await run(setup, batch: 1, cancelAfter: count, stopSequence: sequence)
            let eight = try await run(setup, batch: 8, cancelAfter: count, stopSequence: sequence)
            #expect(one.tokens.count == count)
            #expect(one.reason == (count == 6 ? .stopSequence(sequence) : .cancelled))
            #expect(eight == one, "hybrid \(hybrid), delivered \(count), buffered stop at 6")
        }
    }
}
