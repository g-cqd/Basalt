import BasaltBackends
import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltMetal

/// The one-dispatch attention a prompt chunk runs, against the same chunk run
/// one operation at a time through ``ReferenceBackend``.
///
/// **The invariant, stated plainly.** Not bit equality, and it could not be:
/// this kernel contracts on the matrix units, which take both operands of a
/// multiply at the *cache's* element type, and it folds the softmax into a
/// running maximum that is revised once per block of 32 cached positions. Both
/// reassociate the reduction by construction. What is asserted is token
/// identity — what a greedy generation actually consumes — plus a relative bound
/// on the logits.
///
/// **Two bounds, and the difference between them is a measurement rather than a
/// margin.** Over an fp32 cache this kernel's operands are the same fp32 the
/// split reduction reads and the agreement is 2e-3, the same figure
/// ``MetalDecodeGraphTests`` holds that path to. Over an fp16 cache it is not:
/// the split reduction keeps the query in fp32 and widens each key as it reads
/// it, while the matrix units take both operands at one type, so the query is
/// narrowed to fp16 too and a score loses about eleven bits of its inputs.
/// Measured on these fixtures that is 2.4e-2 against 1.4e-3 for the same
/// geometry through the split reduction — a real loss, taken deliberately, and
/// it is the same one llama.cpp's flash kernel takes for the same reason. The
/// loose bound is therefore not a numerical check; it is a structural one, wide
/// enough to admit the arithmetic and far too tight for a mis-masked position or
/// a plane read at the wrong offset, either of which moves a logit by tens of
/// percent. The tight bound over fp32 is what actually pins the arithmetic, and
/// `bench.py verify` — byte-identical greedy output against llama.cpp on six
/// quantisations — is what pins the consequence.
///
/// **What ``MetalDecodeGraphTests`` leaves untested and this covers.** Those
/// chunks are all narrower than one query tile and all start at ring slot zero,
/// so three things the kernel does never run there: a grid more than one tile
/// wide, a chunk whose causal bound is offset by positions already cached, and a
/// block that stops at the ring's seam.
@Suite("Flash attention over a prompt chunk")
struct MetalFlashAttentionTests {
    /// One model over the oracle and one over the GPU, sharing a checkpoint.
    private struct Pair {
        let reference: LanguageModel
        let compiled: LanguageModel
        let hostCache: InMemoryKeyValueCache
        let deviceCache: MetalKeyValueCache
        let vocabulary: Int
    }

    /// `widths`: every chunk width a region is compiled for. A width
    /// with no region falls back to the per-operation path and would test
    /// nothing, so the caller feeds exactly these.
    private func pair(
        backend: MetalBackend, heads: Int, keyValueHeads: Int, headDimension: Int,
        layers: Int = 2, feedForward: Int = 14, capacity: Int,
        eviction: KeyValueCacheEviction = .refuse, storage: QuantisationScheme = .none(.float16),
        widths: [Int]
    ) async throws -> Pair? {
        var fixture = GraphFixtures(
            width: heads * headDimension, heads: heads, keyValueHeads: keyValueHeads,
            headDimension: headDimension, feedForward: feedForward, layers: layers)
        fixture.fill()
        let weights = try fixture.build()
        let shape = try KeyValueCacheShape(
            architecture: fixture.architecture, capacity: capacity, storage: storage,
            eviction: eviction, budgetBytes: 1 << 24)
        let deviceCache = try MetalKeyValueCache(shape: shape, on: backend)
        let model = try LanguageModel(
            weights: weights,
            dispatcher: BackendDispatcher(backends: [ReferenceBackend(), backend]))
        let prepared = await model.preparingDecode(over: deviceCache)
        let batched = await prepared.model.preparingPrefill(widths: widths, over: deviceCache)
        guard batched.declined.isEmpty else {
            Issue.record("a prompt chunk did not compile: \(batched.declined)")
            return nil
        }
        return Pair(
            reference: try LanguageModel(
                weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend()])),
            compiled: batched.model,
            hostCache: try InMemoryKeyValueCache(shape: shape),
            deviceCache: deviceCache,
            vocabulary: fixture.architecture.vocabularySize)
    }

    /// Every cache element type this backend stores, so a geometry is exercised
    /// at both the arithmetic the matrix units end up doing.
    private static let storages: [QuantisationScheme] = [.none(.float16), .none(.float32)]

    /// What the logits may differ by, given what the kernel's operands are.
    ///
    /// See this suite's own documentation: over fp32 this is the split
    /// reduction's own bound, and over fp16 it is wide enough for a query
    /// narrowed to eleven bits and nothing else.
    ///
    /// - Complexity: O(1).
    private func tolerance(for storage: QuantisationScheme) -> Float {
        storage == .none(.float32) ? 2e-3 : 4e-2
    }

    /// Feeds both models the same chunks and reports the worst disagreement.
    private func compare(
        _ pair: Pair, chunks: [Int], tolerance: Float
    ) throws {
        var state: UInt64 = 0x2545_F491_4F6C_DD1D
        var worst: Float = 0
        var position = 0
        for width in chunks {
            let tokens = (0 ..< width)
                .map { _ -> Int in
                    state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                    return Int(state >> 40) % pair.vocabulary
                }
            let positions = Array(position ..< (position + width))
            position += width
            let expected = try pair.reference.logitsOfLastPosition(
                tokens: tokens, positions: positions, cache: pair.hostCache)
            let produced = try pair.compiled.logitsOfLastPosition(
                tokens: tokens, positions: positions, cache: pair.deviceCache)
            #expect(expected.count == produced.count)
            for index in expected.indices {
                worst = Swift.max(
                    worst,
                    abs(expected[index] - produced[index]) / Swift.max(abs(expected[index]), 1))
            }
            #expect(
                SamplingPolicy.argmax(expected) == SamplingPolicy.argmax(produced),
                "chunk at position \(positions.first ?? 0) chose a different token")
        }
        #expect(worst <= tolerance, "worst relative logit difference \(worst)")
    }

    // MARK: - The gate

    @Test(arguments: storages)
    func `a chunk wider than one query tile is right in every tile`(
        storage: QuantisationScheme
    ) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        // 40 positions is three query tiles, the last of them two thirds empty:
        // the case where a tile's rows run past the chunk and must contribute
        // nothing rather than garbage.
        guard
            let pair = try await pair(
                backend: backend, heads: 4, keyValueHeads: 2, headDimension: 16, capacity: 64,
                storage: storage, widths: [40])
        else { return }
        try compare(pair, chunks: [40], tolerance: tolerance(for: storage))
    }

    @Test(arguments: storages)
    func `a chunk after a chunk masks against what is already cached`(
        storage: QuantisationScheme
    ) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        // Three chunks of nine. The second and third have a causal bound offset
        // by everything before them, which is the term a single-chunk fixture
        // leaves at zero.
        guard
            let pair = try await pair(
                backend: backend, heads: 6, keyValueHeads: 3, headDimension: 8, capacity: 64,
                storage: storage, widths: [9])
        else { return }
        try compare(pair, chunks: [9, 9, 9], tolerance: tolerance(for: storage))
    }

    @Test(arguments: storages)
    func `a chunk that crosses the ring seam reads both sides of it`(
        storage: QuantisationScheme
    ) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        // Capacity 20 with four chunks of seven: the ring is full after the
        // third and the fourth starts at slot 1, so every block of its
        // reduction stops at the seam and resumes at slot zero. Without the
        // stop, a block would read one contiguous run across the seam and score
        // this chunk against the positions its own predecessors evicted.
        guard
            let pair = try await pair(
                backend: backend, heads: 4, keyValueHeads: 1, headDimension: 24, capacity: 20,
                eviction: .slidingWindow, storage: storage, widths: [7])
        else { return }
        try compare(pair, chunks: [7, 7, 7, 7], tolerance: tolerance(for: storage))
        #expect(pair.deviceCache.evictedCount(ofLayer: 0) > 0, "the ring never wrapped")
        #expect(
            pair.deviceCache.evictedCount(ofLayer: 0) == pair.hostCache.evictedCount(ofLayer: 0))
    }

    /// **A block reads its whole width whatever the mask says, and the ring's
    /// last slot is where that runs out of buffer.**
    ///
    /// This is the failure the suite's own seam fixture was already provoking
    /// and could not name. `Flash.metal` clamps `count` at the seam, but `count`
    /// reaches only the softmax: both fragment loops run all
    /// `keysPerBlock / 8` fragments unconditionally, so a block starting at
    /// `slot` reads `slot ..< slot + keysPerBlock` however few of those it is
    /// allowed to score. Past the last plane that is off the end of the
    /// allocation, and what it finds there is whatever the allocator last left
    /// in the page — zeroes on a fresh page, and on a recycled one a bit pattern
    /// that is a NaN about one time in sixteen per element. A zero weight times
    /// a NaN is a NaN, so the accumulator is poisoned, the logits are poisoned,
    /// and the argmax moves. That is a test that fails only sometimes and points
    /// at the wrong thing when it does.
    ///
    /// Re-derived from the kernel's own indexing rather than from
    /// ``MetalKeyValueCache/slack(of:)``, so an arithmetic slip in one is not
    /// copied into both — the same discipline
    /// `the scratch a step is handed is the scratch its kernel carves` applies
    /// to the threadgroup allocation, and for the same reason: neither the
    /// driver nor any narrower fixture diagnoses the short read.
    @Test
    func `a block at the ring's last slot addresses nothing past the allocation`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        for headDimension in stride(from: 8, through: 256, by: 8) {
            var fixture = GraphFixtures(
                width: 4 * headDimension, heads: 4, keyValueHeads: 1,
                headDimension: headDimension, feedForward: 12, layers: 2)
            fixture.fill()
            let capacity = 20
            let shape = try KeyValueCacheShape(
                architecture: fixture.architecture, capacity: capacity,
                storage: .none(.float16), eviction: .slidingWindow, budgetBytes: 1 << 26)
            let cache = try MetalKeyValueCache(shape: shape, on: backend)
            // What `Flash.metal` indexes, spelled the way the kernel spells it.
            // A block based at `keyStore + plane + slot * hd` loads fragment `j`
            // at `(j * 8) * hd + e` and reaches seven rows and seven columns
            // into it, over `FLASH_KEY_FRAGMENTS = keysPerBlock / 8` fragments
            // and `e` up to `width - 8`. None of that consults `count`.
            let width = (headDimension + 7) & ~7
            let planes = shape.layerCount * shape.keyValueHeadCount
            let lastBase = (planes - 1) * capacity * headDimension + (capacity - 1) * headDimension
            let furthest =
                lastBase + (FlashAttentionLayout.keysPerBlock - 8) * headDimension
                + (width - 8) + 7 * headDimension + 7
            let elements = cache.residentByteCount / 2 / TensorDataType.float16.byteWidth
            #expect(
                elements > furthest,
                "head \(headDimension): allocates \(elements) a plane, addresses \(furthest)")
        }
    }

    @Test(arguments: storages)
    func `a head that is not a whole number of fragments is scored over the round-up`(
        storage: QuantisationScheme
    ) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        // A head that is not a multiple of a fragment, so the staged query is
        // zero-filled past its own width and the key plane is read at an offset
        // that runs into the next position. Those products must vanish.
        guard
            let pair = try await pair(
                backend: backend, heads: 3, keyValueHeads: 3, headDimension: 10, capacity: 48,
                storage: storage, widths: [20])
        else { return }
        try compare(pair, chunks: [20], tolerance: tolerance(for: storage))
    }

    @Test(arguments: storages)
    func `a head past the register ceiling still attends in one launch`(
        storage: QuantisationScheme
    ) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        // **The one fixture that runs the threadgroup accumulator, and the only
        // check that the two languages agree about which form runs.** A head of
        // 136 is seventeen fragments, one past what fits in registers, so the
        // shader keeps its output in threadgroup memory — and the encoder has to
        // have allocated the block it keeps it in. If the host's rule and the
        // shader's rule ever part company, this is the shape where the scratch
        // is short by a whole accumulator and the last simdgroup writes off the
        // end of it, which the driver does not diagnose and every narrower
        // fixture would sail past.
        #expect(
            !FlashAttentionLayout(
                headDimension: 136, elementBytes: TensorDataType.float32.byteWidth
            )
            .accumulatesInRegisters)
        guard
            let pair = try await pair(
                backend: backend, heads: 2, keyValueHeads: 1, headDimension: 136, capacity: 48,
                storage: storage, widths: [20])
        else { return }
        try compare(pair, chunks: [20], tolerance: tolerance(for: storage))
    }

    // MARK: - What it lowers to

    @Test
    func `a prompt chunk attends in two launches and a decode step in one`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        var fixture = GraphFixtures(
            width: 32, heads: 4, keyValueHeads: 2, headDimension: 8, feedForward: 12, layers: 3)
        fixture.fill()
        let weights = try fixture.build()
        let support = try ArchitectureSupport(of: weights)
        func steps(atWidth width: Int, head: String?) async throws -> Int {
            let graph = try DecodeGraph.lower(
                of: weights, support: support, layerCount: 3,
                outputNorm: "output_norm.weight", head: head, tokenCount: width)
            return (try await backend.compile(graph) as? MetalCompiledGraph)?.stepCount ?? 0
        }
        // Sixteen nodes a block for the llama shape, and the two paths fold a
        // different four of them.
        //
        // A decode step folds the gated activation and both residual adds
        // *backwards* into the GEMVs that produce them — thirteen nodes — folds
        // the key rotation into the attention launch that reads it, and spends
        // two launches on attention where the graph has one node — the append,
        // and a split whose one-chunk epilogue absorbed the combine — so
        // thirteen a block. Then each of the block's two normalisations is
        // replicated into the projections that read it and stops being a
        // launch: eleven a block. The tail normalisation goes the same way into
        // the head projection, so the constant term is the head alone.
        //
        // A chunk cannot take those two backwards folds: a residual is folded
        // into a GEMV and not into a GEMM. It folds both residuals *forwards*
        // into the normalisations that read them instead, it folds the gated
        // multiply into the up projection's epilogue rather than into the
        // activation — which removes a launch the decode fold does not, because
        // the up projection's output stops being written at all — it takes the
        // same key rotation fold, and it spends *two* launches on attention, the
        // append and this kernel. Twelve a block, plus the normalisation and no
        // head.
        //
        // **The two figures coincided at twelve a block until the combine
        // folded into the registered split's one-chunk epilogue**, which took
        // the decode block to eleven — the append and the reduction, two
        // launches on attention, exactly as many as the chunk's flash pair.
        // What still differs is the constant term: a decode step's is the head
        // projection, which absorbed the tail normalisation; a chunk's is that
        // normalisation, compiled here with no head at all.
        //
        // Pinned rather than derived, and cross-checked: ``MetalDispatchCensusTests``
        // reaches the same two coefficients by differencing two depths, so a
        // lowering change that moved only one of them would fail there as well
        // as here.
        //
        // **Seven a decode block now.** The fused decode attention took both
        // rotations and the append into the reduction (eleven to nine), and the
        // SwiGLU fold made the gate and up projections and their product one
        // launch (nine to seven). A chunk takes neither: its attention is the
        // flash pair and its feed-forward the tiled gated projection.
        let decode = try await steps(atWidth: 1, head: "output.weight")
        let chunk = try await steps(atWidth: 24, head: nil)
        #expect(decode == 3 * 7 + 1, "a decode step compiled \(decode) launches")
        #expect(chunk == 3 * 12 + 1, "a chunk compiled \(chunk) launches")
    }

    @Test
    func `a head too wide for a threadgroup keeps the split reduction`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let limit = backend.context.device.maxThreadgroupMemoryLength
        // The ceiling is a property of the device, so it is found rather than
        // asserted: what the test pins is that one exists, that it is above
        // every head dimension in common use, and that the layout is monotone in
        // the head so the search below is meaningful.
        let widths = stride(from: 8, through: 1024, by: 8)
        let admitted = widths.filter { headDimension in
            FlashAttentionLayout(
                headDimension: headDimension,
                elementBytes: TensorDataType.float32.byteWidth
            )
            .fits(within: limit)
        }
        #expect(admitted.contains(64), "the measured model's head is refused")
        #expect(admitted.contains(128), "the commonest head is refused")
        #expect(admitted.last.map { $0 < 1024 } == true, "no head is ever too wide")
        for headDimension in widths.dropFirst() where admitted.contains(headDimension) {
            #expect(
                admitted.contains(headDimension - 8),
                "\(headDimension) fits but \(headDimension - 8) does not")
        }
    }

    // MARK: - What the specialisation buys, and what it must not get wrong

    @Test
    func `a specialised region runs a pipeline the library alone cannot build`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        var fixture = GraphFixtures(
            width: 64, heads: 4, keyValueHeads: 2, headDimension: 16, feedForward: 12, layers: 2)
        fixture.fill()
        let weights = try fixture.build()
        let graph = try DecodeGraph.lower(
            of: weights, support: try ArchitectureSupport(of: weights), layerCount: 2,
            outputNorm: "output_norm.weight", head: nil, tokenCount: 24)
        guard let region = try await backend.compile(graph) as? MetalCompiledGraph else {
            Issue.record("the chunk did not compile to a Metal region")
            return
        }
        let context = region.context
        let generic = ObjectIdentifier(context.pipeline(.attentionFlashFloat16))
        var found = 0
        for (step, encoding) in zip(region.program.steps, region.program.encodings) {
            guard case .attentionFlash(let headDimension) = step.kernel else { continue }
            found += 1
            #expect(headDimension == 16, "the step did not carry the head it was built for")
            guard let pipeline = encoding.pipeline else { continue }
            // The whole point of the specialisation: the head is compiled in,
            // so the object cannot be the one the library builds without it.
            #expect(
                ObjectIdentifier(pipeline.float16) != generic,
                "a flash step selected the unspecialised kernel")
        }
        #expect(found == 2, "the region has no flash step to check")
    }

    @Test
    func `the scratch a step is handed is the scratch its kernel carves`() throws {
        // **The failure this forecloses is silent.** The kernel cuts its blocks
        // out of one `threadgroup float *` and the encoder says how long that
        // is; a byte short and the last simdgroup writes off the end of the
        // allocation, which the driver does not diagnose. The two now disagree
        // about one whole block — the output accumulator, present in the
        // threadgroup form and absent in the register one — so the rule that
        // decides which form runs has to be the same expression on both sides.
        for headDimension in stride(from: 8, through: 256, by: 8) {
            let fragments = ((headDimension + 7) & ~7) / 8
            let layout = FlashAttentionLayout(
                headDimension: headDimension, elementBytes: TensorDataType.float16.byteWidth)
            #expect(
                layout.accumulatesInRegisters
                    == (fragments <= FlashAttentionLayout.maxRegisterFragments),
                "head \(headDimension) disagrees with the shader's own rule")
            let slots = FlashAttentionLayout.simdgroups * FlashAttentionLayout.rowsPerSimdgroup
            // Re-derived from the kernel's four blocks rather than from the
            // initialiser, so an arithmetic slip in one is not copied into both.
            let scores = slots * FlashAttentionLayout.blockStride * MemoryLayout<Float>.stride
            let staged =
                slots * (layout.queryStride + FlashAttentionLayout.blockStride)
                * TensorDataType.float16.byteWidth
            let outputs =
                layout.accumulatesInRegisters
                ? 0 : slots * layout.outputStride * MemoryLayout<Float>.stride
            #expect(layout.byteCount == outputs + scores + staged, "head \(headDimension)")
        }
    }

    @Test
    func `dropping the accumulator leaves room for more threadgroups on a core`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let limit = backend.context.device.maxThreadgroupMemoryLength
        // The measured model's head, on the element type its cache stores.
        let layout = FlashAttentionLayout(
            headDimension: 64, elementBytes: TensorDataType.float16.byteWidth)
        #expect(layout.accumulatesInRegisters)
        // What the same head cost before the accumulator moved: one more block
        // of `slots * outputStride` floats.
        let slots = FlashAttentionLayout.simdgroups * FlashAttentionLayout.rowsPerSimdgroup
        let previous = layout.byteCount + slots * layout.outputStride * MemoryLayout<Float>.stride
        #expect(
            limit / layout.byteCount > limit / previous,
            "the smaller scratch buys no extra resident threadgroup, which was the point")
    }

    @Test
    func `the cache is allocated with the slack a fragment load overruns into`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        var fixture = GraphFixtures(
            width: 32, heads: 4, keyValueHeads: 2, headDimension: 8, feedForward: 12, layers: 2)
        fixture.fill()
        let shape = try KeyValueCacheShape(
            architecture: fixture.architecture, capacity: 16, storage: .none(.float16),
            budgetBytes: 1 << 24)
        let cache = try MetalKeyValueCache(shape: shape, on: backend)
        let addressed =
            shape.layerCount * shape.keyValueHeadCount * shape.capacity
            * shape.headDimension
        let element = TensorDataType.float16.byteWidth
        // A whole block's width past the last slot a block may start at, less
        // the one position that slot already owns, plus the round-up of one head
        // to a fragment: what `Flash.metal`'s widest read reaches past the end
        // of the last plane. The block is read in full whatever the mask allows,
        // so it is `keysPerBlock` here and not the seven a single fragment
        // overruns by.
        let slack = (FlashAttentionLayout.keysPerBlock - 2) * 8 + 8
        #expect(cache.residentByteCount == 2 * (addressed + slack) * element)
        // And zero there, because the weight multiplying it is an exact zero and
        // zero times a NaN is a NaN.
        let raw = unsafe UnsafeRawBufferPointer(
            start: cache.planes.values.contents(), count: cache.planes.values.length)
        #expect(unsafe raw.allSatisfy { $0 == 0 })
    }
}
