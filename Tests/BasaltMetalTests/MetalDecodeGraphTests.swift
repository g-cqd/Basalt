import BasaltBackends
import BasaltCore
import Foundation
import Testing

@testable import BasaltMetal

/// A whole decode step compiled into one region, against the same step run one
/// operation at a time through ``ReferenceBackend``.
///
/// **The invariant being asserted, stated plainly.** Not bit equality: the fused
/// path reassociates three reductions — the normalisation's sum of squares
/// across 256 lanes, the attention score across 32, and the softmax into an
/// online running maximum — and a reassociated sum differs in the last few bits
/// by construction. What is asserted is **token identity**, which is what a
/// greedy generation actually consumes, plus a relative bound on the logits
/// tight enough that a dropped *term* could not hide inside it. A missing
/// normalisation or a mis-paired rotation moves a logit by percent, not by
/// 1e-4.
///
/// **The geometry is deliberately awkward**, for the reason
/// `AttentionReductionTests` gives: a head 6 wide and a cache length of 7
/// straddle every four-element group a vectorised reduction splits into, and
/// grouped queries with three query heads per cached plane exercise the index
/// arithmetic that a multi-head-only fixture would leave untouched.
@Suite("Compiled decode region")
struct MetalDecodeGraphTests {
    private struct Setup {
        let reference: LanguageModel
        let compiled: LanguageModel
        let hostCache: InMemoryKeyValueCache
        let deviceCache: MetalKeyValueCache
        let vocabulary: Int
    }

    /// Builds the same model twice: once over the oracle alone, once over the
    /// GPU with its decode step compiled.
    private func setup(
        backend: MetalBackend, storage: QuantisationScheme, layers: Int = 3, heads: Int = 6,
        keyValueHeads: Int = 2, headDimension: Int = 6, feedForward: Int = 14,
        capacity: Int = 24, pairing: RotaryPairing = .interleaved,
        eviction: KeyValueCacheEviction = .refuse
    ) async throws -> Setup? {
        var fixture = GraphFixtures(
            width: heads * headDimension, heads: heads, keyValueHeads: keyValueHeads,
            headDimension: headDimension, feedForward: feedForward, layers: layers,
            pairing: pairing)
        fixture.fill()
        let weights = try fixture.build()
        let oracle = BackendDispatcher(backends: [ReferenceBackend()])
        let mixed = BackendDispatcher(backends: [ReferenceBackend(), backend])
        let shape = try KeyValueCacheShape(
            architecture: fixture.architecture, capacity: capacity, storage: storage,
            eviction: eviction, budgetBytes: 1 << 24)
        let deviceCache = try MetalKeyValueCache(shape: shape, on: backend)
        let model = try LanguageModel(weights: weights, dispatcher: mixed)
        let prepared = await model.preparingDecode(over: deviceCache)
        guard prepared.model.compiledDecoder != nil else {
            Issue.record("the decode step did not compile: \(prepared.declined ?? "no reason")")
            return nil
        }
        return Setup(
            reference: try LanguageModel(weights: weights, dispatcher: oracle),
            compiled: prepared.model,
            hostCache: try InMemoryKeyValueCache(shape: shape),
            deviceCache: deviceCache,
            vocabulary: fixture.architecture.vocabularySize)
    }

    /// Runs both models over the same token stream and reports the worst
    /// disagreement.
    ///
    /// The stream is driven by the *oracle's* argmax, so both models always see
    /// the same input and a divergence is visible as a logit difference at the
    /// step it happens rather than as two runs that wandered apart.
    private func compare(
        _ setup: Setup, prefill: Int, decode: Int, tolerance: Float
    ) throws -> (worst: Float, tokens: [Int]) {
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        let prompt = (0..<prefill).map { _ -> Int in
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Int(state >> 40) % setup.vocabulary
        }
        let positions = Array(0..<prefill)
        let expectedPrefill = try setup.reference.logitsOfLastPosition(
            tokens: prompt, positions: positions, cache: setup.hostCache)
        let producedPrefill = try setup.compiled.logitsOfLastPosition(
            tokens: prompt, positions: positions, cache: setup.deviceCache)

        var worst: Float = 0
        func account(_ expected: [Float], _ produced: [Float], step: String) throws {
            #expect(expected.count == produced.count)
            for index in expected.indices {
                let scale = Swift.max(abs(expected[index]), 1)
                worst = Swift.max(worst, abs(expected[index] - produced[index]) / scale)
            }
            #expect(
                SamplingPolicy.argmax(expected) == SamplingPolicy.argmax(produced),
                "\(step): the compiled region chose a different token")
        }
        try account(expectedPrefill, producedPrefill, step: "prefill")

        var tokens = [SamplingPolicy.argmax(expectedPrefill)]
        for step in 1..<Swift.max(decode, 2) {
            let position = prefill + step - 1
            let expected = try setup.reference.logitsOfLastPosition(
                tokens: [tokens[step - 1]], positions: [position], cache: setup.hostCache)
            let produced = try setup.compiled.logitsOfLastPosition(
                tokens: [tokens[step - 1]], positions: [position], cache: setup.deviceCache)
            try account(expected, produced, step: "decode[\(step)]")
            tokens.append(SamplingPolicy.argmax(expected))
        }
        #expect(worst <= tolerance, "worst relative logit difference \(worst)")
        return (worst, tokens)
    }

    // MARK: - The gate

    @Test(arguments: [QuantisationScheme.none(.float32), .none(.float16)])
    func `a compiled decode step chooses the same tokens as the per-operation path`(
        storage: QuantisationScheme
    ) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        guard let setup = try await setup(backend: backend, storage: storage) else { return }
        // Seven prefill positions then eight decode steps: cache lengths 7
        // through 15, none of them a multiple of four, and a prefill that is not
        // one either.
        _ = try compare(setup, prefill: 7, decode: 9, tolerance: 2e-3)
    }

    @Test(arguments: [RotaryPairing.interleaved, .halved])
    func `both rotary pairings survive the compiled path`(
        pairing: RotaryPairing
    ) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        guard
            let setup = try await setup(
                backend: backend, storage: .none(.float32), pairing: pairing)
        else { return }
        _ = try compare(setup, prefill: 5, decode: 6, tolerance: 2e-3)
    }

    @Test
    func `multi-query attention shares one cached plane across every query head`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        guard
            let setup = try await setup(
                backend: backend, storage: .none(.float32), layers: 2, heads: 4,
                keyValueHeads: 1, headDimension: 10, feedForward: 9)
        else { return }
        _ = try compare(setup, prefill: 6, decode: 7, tolerance: 2e-3)
    }

    @Test
    func `plain multi-head attention survives the same path`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        guard
            let setup = try await setup(
                backend: backend, storage: .none(.float32), layers: 2, heads: 3,
                keyValueHeads: 3, headDimension: 8, feedForward: 11)
        else { return }
        _ = try compare(setup, prefill: 3, decode: 5, tolerance: 2e-3)
    }

    @Test
    func `a wrapped ring is read from the seam, not from slot zero`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        // Capacity 12 with a prefill of 9 and 9 decode steps: the ring wraps at
        // step 4 and every step after it starts mid-buffer. This is the only
        // case where the attention kernel's `start` is non-zero, so without it
        // the modulo in that kernel is never exercised at all — and an
        // off-by-one there produces fluent output that has quietly forgotten
        // which position is which.
        guard
            let setup = try await setup(
                backend: backend, storage: .none(.float32), layers: 2, heads: 4,
                keyValueHeads: 2, headDimension: 8, feedForward: 10, capacity: 12,
                eviction: .slidingWindow)
        else { return }
        _ = try compare(setup, prefill: 9, decode: 10, tolerance: 2e-3)
        #expect(setup.deviceCache.evictedCount(ofLayer: 0) > 0, "the ring never wrapped")
        #expect(
            setup.deviceCache.evictedCount(ofLayer: 0)
                == setup.hostCache.evictedCount(ofLayer: 0))
    }

    // MARK: - What the region is, and what it refuses

    @Test
    func `the whole decode step is one region with nothing left over`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        var fixture = GraphFixtures(
            width: 24, heads: 4, keyValueHeads: 2, headDimension: 6, feedForward: 10, layers: 3)
        fixture.fill()
        let weights = try fixture.build()
        let support = try ArchitectureSupport(of: weights)
        let graph = try DecodeGraph.lower(
            of: weights, support: support, layerCount: 3, outputNorm: "output_norm.weight",
            head: "output.weight")
        let plan = BackendDispatcher(backends: [ReferenceBackend(), backend]).plan(graph)
        #expect(plan.fallbackNodes.isEmpty, "nodes left to the per-operation path")
        #expect(plan.regions.count == 1, "the step splits into \(plan.regions.count) regions")
        #expect(plan.dispatchCount == 1, "one submission per token is the whole point")
        #expect(plan.regions.first?.nodes == 0..<graph.nodes.count)
        // Sixteen nodes a block for the llama shape, plus the final
        // normalisation and the head.
        #expect(graph.nodes.count == 3 * 16 + 2)

        // And what that costs to run, which is the number this whole exercise
        // is about. A node is not a kernel launch: attention needs three — the
        // append, the split reduction and the combine — because a dispatch has
        // no global barrier and only the boundary between two does. So a
        // three-block model encodes 3 × 18 + 2 launches, all of them into one
        // command buffer, committed once.
        let compiled = try await backend.compile(graph)
        #expect((compiled as? MetalCompiledGraph)?.stepCount == 3 * 18 + 2)
        #expect(compiled.coveredNodes == 0..<graph.nodes.count)
    }

    @Test
    func `a region that attends refuses a cache it cannot address`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        var fixture = GraphFixtures(
            width: 24, heads: 4, keyValueHeads: 2, headDimension: 6, feedForward: 10, layers: 2)
        fixture.fill()
        let weights = try fixture.build()
        let shape = try KeyValueCacheShape(
            architecture: fixture.architecture, capacity: 16, storage: .none(.float16),
            budgetBytes: 1 << 24)
        let host = try InMemoryKeyValueCache(shape: shape)
        let model = try LanguageModel(
            weights: weights,
            dispatcher: BackendDispatcher(backends: [ReferenceBackend(), backend]))
        let prepared = await model.preparingDecode(over: host)
        #expect(prepared.model.compiledDecoder == nil)
        #expect(prepared.declined != nil, "a refusal must say why")
        // And the model it hands back still works, one operation at a time.
        let logits = try prepared.model.logitsOfLastPosition(
            tokens: [1, 2, 3], positions: [0, 1, 2], cache: host)
        #expect(logits.count == fixture.architecture.vocabularySize)
    }

    @Test
    func `a region over more than one token is refused by name`() async throws {
        var fixture = GraphFixtures(
            width: 16, heads: 2, keyValueHeads: 2, headDimension: 8, feedForward: 8, layers: 1)
        fixture.fill()
        let weights = try fixture.build()
        let support = try ArchitectureSupport(of: weights)
        // Prefill runs the per-operation path, where 211 round trips are 4% of
        // the wall time rather than 95%, so a multi-token region would buy
        // nothing and would need a broadcast this IR has no node for.
        #expect(throws: EngineError.self) {
            _ = try DecodeGraph.lower(
                of: weights, support: support, layerCount: 1,
                outputNorm: "output_norm.weight", head: "output.weight", tokenCount: 4)
        }
    }
}
