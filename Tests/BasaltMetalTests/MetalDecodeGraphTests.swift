import BasaltBackends
import BasaltCore
import Foundation
import Synchronization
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
    ///
    /// `prefillWidth`: the prompt width to compile a batched region
    /// for, so that the comparison below exercises the compiled *prefill* path
    /// as well as the compiled decode one. Every caller passes the same number
    /// it later hands ``compare(_:prefill:decode:tolerance:)``, because a
    /// region is compiled for a width and a mismatch would silently fall back
    /// to the per-operation path and test nothing.
    private func setup(
        backend: MetalBackend, storage: QuantisationScheme, layers: Int = 3, heads: Int = 6,
        keyValueHeads: Int = 2, headDimension: Int = 6, feedForward: Int = 14,
        capacity: Int = 24, pairing: RotaryPairing = .interleaved,
        eviction: KeyValueCacheEviction = .refuse, prefillWidth: Int,
        weightStorage: TensorDataType = .float32, attentionBiases: Bool = false
    ) async throws -> Setup? {
        var fixture = GraphFixtures(
            width: heads * headDimension, heads: heads, keyValueHeads: keyValueHeads,
            headDimension: headDimension, feedForward: feedForward, layers: layers,
            pairing: pairing)
        fixture.fill(attentionBiases: attentionBiases)
        let weights = try fixture.build(storage: weightStorage)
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
        let batched = await prepared.model.preparingPrefill(
            widths: [prefillWidth], over: deviceCache)
        guard batched.declined.isEmpty else {
            Issue.record("the prompt chunk did not compile: \(batched.declined)")
            return nil
        }
        return Setup(
            reference: try LanguageModel(weights: weights, dispatcher: oracle),
            compiled: batched.model,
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
        let prompt = (0 ..< prefill)
            .map { _ -> Int in
                state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                return Int(state >> 40) % setup.vocabulary
            }
        let positions = Array(0 ..< prefill)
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
        for step in 1 ..< Swift.max(decode, 2) {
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
        guard let setup = try await setup(backend: backend, storage: storage, prefillWidth: 7)
        else { return }
        // Seven prefill positions then eight decode steps: cache lengths 7
        // through 15, none of them a multiple of four, and a prefill that is not
        // one either.
        _ = try compare(setup, prefill: 7, decode: 9, tolerance: 2e-3)
    }

    /// The same comparison against **fp16 weights**, which is the only shape
    /// that reaches two of this backend's newer paths.
    ///
    /// A projection whose weights are fp16 takes the mixed-precision GEMM
    /// family, and that is what makes ``MetalNarrowing`` keep the two
    /// normalisations in fp16 and what makes the gated feed-forward's multiply
    /// land in the up projection's epilogue. Against fp32 weights neither
    /// happens, so every other case in this suite exercises the wide, ungated
    /// kernels and would pass with both of those paths broken.
    ///
    /// The oracle reads the same fp16 tensors, so the rounding under test is the
    /// *activation's* and not the weights'.
    ///
    /// **The tolerance is an order of magnitude looser than every other case
    /// here, and that is the point rather than a concession.** The oracle
    /// multiplies fp32 activations by fp32-widened weights; this region
    /// multiplies fp16 by fp16 on the matrix units. It always did — the staging
    /// narrowed the operand whatever it arrived in — so what narrowing changes
    /// is where the rounding happens and not whether it does, and the measured
    /// worst here is 1.03e-2 relative with every argmax agreeing. What this
    /// suite can check is that the region still chooses the same tokens; that
    /// the narrowing changes no *byte* of the region's own output is checked
    /// where it can be, by `bench.py verify` against llama.cpp's greedy text.
    @Test
    func `narrowed activations and a gated epilogue agree with the oracle`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        guard
            let setup = try await setup(
                backend: backend, storage: .none(.float16), prefillWidth: 7,
                weightStorage: .float16)
        else { return }
        _ = try compare(setup, prefill: 7, decode: 9, tolerance: 2e-2)
    }

    /// **The fold that moves a bias into a GEMV, checked against a backend that
    /// has never heard of it.** ``MetalGraphFusionTests`` says the plan is the
    /// one intended and ``MetalDispatchCensusTests`` says it costs a level;
    /// neither would notice a fold that added the *right* number of values from
    /// the *wrong* row — a bias read at the residual's stride, or a key
    /// projection handed the query's bias. Both produce fluent text. Here the
    /// same weights run through ``ReferenceBackend``, which adds every bias with
    /// an ordinary elementwise pass, and the two are required to choose the same
    /// token at every step of a prefill and nine decodes.
    ///
    /// Run at both widths on purpose: above one position the fold is declined
    /// and the adds keep their launches, so the prefill half of this is the
    /// control and the decode half is the fold.
    @Test
    func `a projection that adds its own bias agrees with the oracle`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        guard
            let setup = try await setup(
                backend: backend, storage: .none(.float32), prefillWidth: 5,
                attentionBiases: true)
        else { return }
        _ = try compare(setup, prefill: 5, decode: 9, tolerance: 2e-3)
    }

    /// The same weights with the fold switched off, so that "the biased region
    /// agrees with the oracle" is not being satisfied by a plan that quietly
    /// declined to fold anything.
    @Test
    func `the same region with the bias fold declined agrees too`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        try await MetalGraphFusion.$foldsProjectionBias.withValue(false) {
            guard
                let setup = try await setup(
                    backend: backend, storage: .none(.float32), prefillWidth: 5,
                    attentionBiases: true)
            else { return }
            _ = try compare(setup, prefill: 5, decode: 9, tolerance: 2e-3)
        }
    }

    @Test(arguments: [RotaryPairing.interleaved, .halved])
    func `both rotary pairings survive the compiled path`(
        pairing: RotaryPairing
    ) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        guard
            let setup = try await setup(
                backend: backend, storage: .none(.float32), pairing: pairing,
                prefillWidth: 5)
        else { return }
        _ = try compare(setup, prefill: 5, decode: 6, tolerance: 2e-3)
    }

    @Test
    func `multi-query attention shares one cached plane across every query head`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        guard
            let setup = try await setup(
                backend: backend, storage: .none(.float32), layers: 2, heads: 4,
                keyValueHeads: 1, headDimension: 10, feedForward: 9, prefillWidth: 6)
        else { return }
        _ = try compare(setup, prefill: 6, decode: 7, tolerance: 2e-3)
    }

    @Test
    func `plain multi-head attention survives the same path`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        guard
            let setup = try await setup(
                backend: backend, storage: .none(.float32), layers: 2, heads: 3,
                keyValueHeads: 3, headDimension: 8, feedForward: 11, prefillWidth: 3)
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
                eviction: .slidingWindow, prefillWidth: 9)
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
        #expect(plan.regions.first?.nodes == 0 ..< graph.nodes.count)
        // Sixteen nodes a block for the llama shape, plus the final
        // normalisation and the head.
        #expect(graph.nodes.count == 3 * 16 + 2)

        // And what that costs to run, which is the number this whole exercise
        // is about. A node is not a kernel launch, in either direction. Attention
        // needs *three* — the append, the split reduction and the combine —
        // because a dispatch has no global barrier and only the boundary between
        // two does, which would make a block eighteen launches. Four of those
        // eighteen are then folded away by ``MetalGraphFusion``: the activation
        // and the multiply that gates it become one, each of the two residual
        // adds is folded into the projection that feeds it, and the key rotation
        // is folded into the attention launch that reads it. Fourteen a block —
        // and then *twelve*, because each of the two normalisations is
        // replicated into the two or three projections that read it and stops
        // being a launch of its own. The region's tail normalisation goes the
        // same way into the head projection, which is why the constant term is
        // one rather than two. All encoded into one command buffer, committed
        // once.
        //
        // Two of those folds also remove a *barrier*, which is worth more than
        // the launch.
        //
        // The key rotation does it, but not because it stood between the append
        // and the reduction. It did not, and those two can never share a group:
        // the append writes the cache planes the reduction reads. It stood beside
        // the *query* rotation, which is independent of it and was co-dispatched
        // with it. The append waited on that group only because the key rotation
        // was in it; folded away, the append depends on the key projection two
        // groups earlier, so it and the query rotation now go out together.
        //
        // And a normalisation replicated into all of its readers leaves nothing
        // in the trio writing what another reads, which empties the boundary in
        // front of them. See ``MetalDispatchCensusTests``, which pins groups
        // rather than launches.
        //
        // Pinned rather than derived, because the whole point of the fusion is
        // that this number goes down: at ~3.1 µs of host encode each, the launches
        // it removes from a thirty-block step are ~0.37 ms of a token measured
        // at 6.5.
        let compiled = try await backend.compile(graph)
        // Seven a block since the gate and up projections and their `silu(g) · u` became one SwiGLU
        // GEMV (nine before it; eleven before the fused decode attention, twelve before the combine
        // fold), plus one for the output head.
        #expect((compiled as? MetalCompiledGraph)?.stepCount == 3 * 7 + 1)
        #expect(compiled.coveredNodes == 0 ..< graph.nodes.count)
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
    func `a prompt chunk is one region whose launches do not scale with its width`()
        async throws
    {
        guard let backend = MetalFixtures.backend() else { return }
        var fixture = GraphFixtures(
            width: 16, heads: 2, keyValueHeads: 2, headDimension: 8, feedForward: 8, layers: 3)
        fixture.fill()
        let weights = try fixture.build()
        let support = try ArchitectureSupport(of: weights)
        // `head: nil` — a prompt wants the logits of its last position only, so
        // the region stops at the normalisation and the head runs over one row
        // outside it. Keeping it inside would multiply a 49152-wide projection
        // by the batch to throw all but one row of it away.
        let graph = try DecodeGraph.lower(
            of: weights, support: support, layerCount: 3,
            outputNorm: "output_norm.weight", head: nil, tokenCount: 12)
        #expect(graph.outputs.first?.shape.dimensions == [16, 12])
        let plan = BackendDispatcher(backends: [ReferenceBackend(), backend]).plan(graph)
        #expect(plan.fallbackNodes.isEmpty, "nodes left to the per-operation path")
        #expect(plan.dispatchCount == 1, "a whole prompt chunk is one submission")

        // The launch count is a property of the graph, not of the batch: the
        // same fifteen nodes a block, at any width. What scales with the width
        // is the threadgroup count inside each launch.
        let narrow = try await backend.compile(graph)
        let wide = try await backend.compile(
            try DecodeGraph.lower(
                of: weights, support: support, layerCount: 3,
                outputNorm: "output_norm.weight", head: nil, tokenCount: 64))
        #expect((narrow as? MetalCompiledGraph)?.stepCount == (wide as? MetalCompiledGraph)?.stepCount)
    }

    @Test
    func `no concurrent group holds two steps that touch the same buffer`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        var fixture = GraphFixtures(
            width: 24, heads: 4, keyValueHeads: 2, headDimension: 6, feedForward: 10, layers: 3)
        fixture.fill()
        let weights = try fixture.build()
        let support = try ArchitectureSupport(of: weights)
        let graph = try DecodeGraph.lower(
            of: weights, support: support, layerCount: 3, outputNorm: "output_norm.weight",
            head: "output.weight")
        guard let compiled = try await backend.compile(graph) as? MetalCompiledGraph else {
            Issue.record("the decode step did not compile")
            return
        }
        let program = compiled.program

        // The invariant the concurrent encoder rests on, checked directly rather
        // than inferred from output being right: within a group nothing writes
        // what another step reads or writes. Getting this wrong does not throw —
        // it races, and a race here produces fluent text.
        for group in program.groups {
            var reads: Set<MetalGraphStep.Source> = []
            var writes: Set<MetalGraphStep.Source> = []
            for index in group {
                let step = program.steps[index]
                let stepWrites = Set(step.writes)
                #expect(stepWrites.isDisjoint(with: writes), "two writers in one group")
                #expect(stepWrites.isDisjoint(with: reads), "a write beside a read")
                #expect(Set(step.reads).isDisjoint(with: writes), "a read beside a write")
                reads.formUnion(step.reads)
                writes.formUnion(stepWrites)
            }
        }
        // And the groups cover every step exactly once, in order — a step left
        // out would simply never run.
        #expect(program.groups.map(\.count).reduce(0, +) == program.steps.count)
        #expect(program.groups.first?.lowerBound == 0)
        #expect(program.groups.last?.upperBound == program.steps.count)
        // Worth having fewer of them than steps, which is the whole point: a
        // block's three query/key/value projections read one normalisation and
        // write three different buffers.
        #expect(compiled.barrierCount < compiled.stepCount - 1)
    }

    @Test
    func `a batched region reuses activation buffers instead of one per value`()
        async throws
    {
        guard let backend = MetalFixtures.backend() else { return }
        var fixture = GraphFixtures(
            width: 16, heads: 2, keyValueHeads: 2, headDimension: 8, feedForward: 8, layers: 6)
        fixture.fill()
        let weights = try fixture.build()
        let support = try ArchitectureSupport(of: weights)
        func activationBytes(at width: Int) async throws -> Int {
            let graph = try DecodeGraph.lower(
                of: weights, support: support, layerCount: 6,
                outputNorm: "output_norm.weight", head: nil, tokenCount: width)
            let compiled = try await backend.compile(graph) as? MetalCompiledGraph
            return compiled?.activationByteCount ?? 0
        }
        // Six blocks of fifteen values each, at 16 wide. Without recycling the
        // total would grow with the layer count; with it the live set is a
        // handful of buffers, so doubling the *width* at most doubles the bytes
        // rather than doubling a per-value sum that was already thirty times
        // larger than it needed to be.
        let narrow = try await activationBytes(at: 8)
        let wide = try await activationBytes(at: 16)
        #expect(narrow > 0)
        #expect(wide <= narrow * 3, "\(wide) bytes at 16 against \(narrow) at 8")
        // The graph names 6 · 15 + 1 values; a region that gave each its own
        // buffer would hold far more than the dozen the live set needs.
        #expect(wide < 6 * 15 * 16 * 16 * 4, "buffers are not being reused")
    }
}
