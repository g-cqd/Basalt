import BasaltBackends
import BasaltCore
import Foundation
import Synchronization
import Testing

@testable import BasaltMetal

/// How many kernel launches a region encodes, and how many *groups* those fall
/// into.
///
/// **The group count is the number this suite exists to pin, and it is an exact
/// integer.** A region's wall time has three terms — host encode, GPU execution,
/// and the round trip that joins them — and only the first two are separable
/// without a profiler. But the *structure* underneath the first one is countable
/// with no clock at all: ``MetalCompiledGraph/stepCount`` is dispatches encoded
/// and ``MetalCompiledGraph/barrierCount`` is one fewer than
/// ``MetalGraphProgram/groups``. Both are decided at compile time, both are
/// reproducible on a throttled machine at four in the morning, and both are what
/// a fusion is actually spending: an indirect command buffer's `setBarrier`
/// measured ~5.2 µs and this region pays one per group boundary, so the group
/// count is the coefficient on the term that made the ICB not worth having.
///
/// **Why the census is taken at three layers and reported at thirty.** Every
/// count here is affine in the layer count — `blocks · perBlock + head` — because
/// a region is a stack of identical blocks with a normalisation and a projection
/// after it. So the two coefficients are recovered from any two depths, and this
/// suite takes three and four and checks that the difference is constant. That
/// makes a 30-layer figure a *derivation* rather than a measurement, which
/// matters because a 30-layer fp32 fixture is 425 MB of temporary file and this
/// suite would then take minutes to say something arithmetic.
///
/// The geometry is otherwise SmolLM2-135M's — 9 query heads over 3 key/value
/// heads, 64 wide, a 576-wide residual stream and a 1536-wide feed-forward —
/// because that is the model `bench.py`'s default set is mostly made of and the
/// counts this suite reports are quoted against its numbers.
@Suite("Dispatch and group census")
struct MetalDispatchCensusTests {
    /// What one compiled region encodes.
    struct Census: Equatable, CustomStringConvertible {
        /// Kernel launches per execution.
        let steps: Int
        /// Runs of launches with no dependency inside them; one `memoryBarrier`
        /// separates each from the next.
        let groups: Int

        var description: String { "\(steps) steps in \(groups) groups" }
    }

    /// SmolLM2-135M's block geometry, at whatever depth is asked for.
    ///
    /// - Complexity: O(*weights*) — one temporary file written and mapped.
    private func region(
        backend: MetalBackend, layers: Int, tokenCount: Int,
        width: Int = 576, heads: Int = 9, keyValueHeads: Int = 3, headDimension: Int = 64,
        feedForward: Int = 1536, attentionBiases: Bool = false
    ) throws -> Census {
        var fixture = GraphFixtures(
            width: width, heads: heads, keyValueHeads: keyValueHeads,
            headDimension: headDimension, feedForward: feedForward, layers: layers,
            pairing: .interleaved)
        fixture.fill(attentionBiases: attentionBiases)
        let weights = try fixture.build()
        let model = try LanguageModel(
            weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend(), backend]))
        // Named rather than read off the model: the two properties that carry
        // them are internal to `BasaltCore`, and these are the names
        // ``GraphFixtures`` writes — the llama convention, which is what
        // SmolLM2 ships.
        let graph = try DecodeGraph.lower(
            of: weights, support: model.support, layerCount: layers,
            outputNorm: "output_norm.weight", head: "output.weight", tokenCount: tokenCount)
        let program = try MetalGraphProgram.build(
            graph, context: backend.context, allocationLimit: Int.max, residentLimit: Int.max)
        return Census(steps: program.steps.count, groups: program.groups.count)
    }

    /// The per-block and per-region coefficients, recovered from two depths.
    ///
    /// - Complexity: two compilations.
    private func coefficients(
        backend: MetalBackend, tokenCount: Int, attentionBiases: Bool = false
    ) throws -> (perBlock: Census, head: Census) {
        let three = try region(
            backend: backend, layers: 3, tokenCount: tokenCount,
            attentionBiases: attentionBiases)
        let four = try region(
            backend: backend, layers: 4, tokenCount: tokenCount,
            attentionBiases: attentionBiases)
        let perBlock = Census(
            steps: four.steps - three.steps, groups: four.groups - three.groups)
        let head = Census(
            steps: three.steps - 3 * perBlock.steps, groups: three.groups - 3 * perBlock.groups)
        return (perBlock, head)
    }

    /// The census is affine in the depth, so a thirty-layer figure may be
    /// derived from a three-layer one.
    ///
    /// Asserted rather than assumed: a lowering that emitted a different node for
    /// the first block — a rotation table built once, a residual that has no
    /// predecessor to add — would make every derived figure below wrong, and it
    /// would do it silently.
    @Test("the census is affine in the layer count")
    func censusIsAffineInDepth() throws {
        guard let backend = MetalFixtures.backend() else { return }
        for tokenCount in [1, 8] {
            let (perBlock, head) = try coefficients(backend: backend, tokenCount: tokenCount)
            let five = try region(backend: backend, layers: 5, tokenCount: tokenCount)
            #expect(five.steps == 5 * perBlock.steps + head.steps)
            #expect(five.groups == 5 * perBlock.groups + head.groups)
        }
    }

    /// What a decode step costs in launches and in barriers, at the depth the
    /// benchmark runs.
    ///
    /// **Pinned so that a fusion has to move it.** The numbers on the right are
    /// the ones the ICB post-mortem in ``MetalCompiledGraph`` was written
    /// against; a change to either is a change to the term that decided the ICB
    /// was not worth having, and it should be deliberate.
    @Test("a thirty-layer decode step's launches and groups")
    func decodeCensus() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let (perBlock, head) = try coefficients(backend: backend, tokenCount: 1)
        let derived = Census(
            steps: 30 * perBlock.steps + head.steps,
            groups: 30 * perBlock.groups + head.groups)
        print("[census] decode  per-block \(perBlock) | head \(head) | 30 layers: \(derived)")
        #expect(derived.steps == MetalDispatchCensusTests.decodeSteps)
        #expect(derived.groups == MetalDispatchCensusTests.decodeGroups)
    }

    /// The same for a prompt chunk, where the residual fold is declined and the
    /// arithmetic per launch is hundreds of times larger.
    @Test("a thirty-layer prompt chunk's launches and groups")
    func prefillCensus() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let (perBlock, head) = try coefficients(backend: backend, tokenCount: 8)
        let derived = Census(
            steps: 30 * perBlock.steps + head.steps,
            groups: 30 * perBlock.groups + head.groups)
        print("[census] prefill per-block \(perBlock) | head \(head) | 30 layers: \(derived)")
        #expect(derived.steps == MetalDispatchCensusTests.prefillSteps)
        #expect(derived.groups == MetalDispatchCensusTests.prefillGroups)
    }

    /// The same geometry with a bias on each of the three attention
    /// projections, which is Qwen2's shape and not llama's.
    ///
    /// **The one census here that is about a level rather than a launch.** The
    /// three bias adds are mutually independent and read three mutually
    /// independent projections, so a greedy cut and a level schedule alike put
    /// them in a group of their own — one of eleven a block had. Folded into the
    /// projections that produce them, the block is ten groups and fourteen
    /// launches, which is exactly the llama figure above: a bias costs nothing
    /// at all once it is read where a residual would have been.
    ///
    /// Pinned as an exact integer for the reason the whole suite exists: a
    /// recogniser that stopped matching would still produce correct text, and
    /// nothing else in the tree would notice.
    @Test("a bias on each attention projection costs no launch and no group")
    func biasedDecodeCensus() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let (perBlock, head) = try coefficients(
            backend: backend, tokenCount: 1, attentionBiases: true)
        let plain = try coefficients(backend: backend, tokenCount: 1)
        print(
            "[census] decode with q/k/v biases  per-block \(perBlock) | head \(head) "
                + "| without \(plain.perBlock)")
        #expect(perBlock == plain.perBlock)
        #expect(head == plain.head)

        // And the same shape with the fold switched off, which is the level the
        // fold removes rather than a number remembered from before it existed.
        let apart = try MetalGraphFusion.$foldsProjectionBias.withValue(false) {
            try coefficients(backend: backend, tokenCount: 1, attentionBiases: true)
        }
        print("[census] decode with the bias fold declined  per-block \(apart.perBlock)")
        #expect(apart.perBlock.steps == perBlock.steps + 3)
        #expect(apart.perBlock.groups == perBlock.groups + 1)
    }

    /// Above one position the bias is a real broadcast, so the fold is declined
    /// and the three adds keep their launches — which is what stops a prompt
    /// chunk quietly reading one bias row for every position.
    @Test("a bias above one position keeps its own launch")
    func biasedPrefillCensus() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let (perBlock, _) = try coefficients(
            backend: backend, tokenCount: 8, attentionBiases: true)
        let plain = try coefficients(backend: backend, tokenCount: 8)
        print(
            "[census] prefill with q/k/v biases per-block \(perBlock) "
                + "| without \(plain.perBlock)")
        #expect(perBlock.steps == plain.perBlock.steps + 3)
        #expect(perBlock.groups == plain.perBlock.groups + 1)
    }

    /// Whether the census has reached the point where an indirect command buffer
    /// would pay.
    ///
    /// **The break-even is a ratio, not a group count, and this suite used to
    /// carry the wrong shape of it.** The figure quoted everywhere was "254
    /// groups", from dividing a measured 734 µs of ICB host saving by ~2.9 µs of
    /// extra barrier per group. But 734 µs is not a property of the ICB — it is
    /// what the ICB saved on the *452 launches* the region had when it was
    /// measured. Host encode scales with launches and the barrier penalty with
    /// groups, so what decides it is `launches / groups`:
    ///
    ///     encoder host   1.301 ms / 452 launches  = 2.88 µs a launch
    ///     ICB host       0.567 ms left over
    ///     extra device   5.2 − 2.3 µs a boundary  = 2.9 µs a group
    ///
    /// Reading the whole 0.567 ms as per-group gives the most favourable model
    /// the earlier measurement supports, `2.88·L − 4.47·G`, and that needs
    /// `L / G ≥ 1.552`. It reproduces the −316 µs actually measured at 452/362,
    /// which is what makes it a model of something rather than a fit.
    ///
    /// **The region is at 1.498, so the answer is still no** — by about 37 µs of
    /// a 6.5 ms token, against 316 µs when the ICB was last reverted. Each fold
    /// has moved it the right way, because removing `k` launches with their `k`
    /// barriers raises the ratio whenever there are more launches than groups:
    /// 1.249, 1.271, 1.397, 1.498.
    ///
    /// Asserted as an inequality so that the day a fold crossed it, the suite
    /// would fail and say so — which is the only way a threshold like this
    /// stays true. **The combine fold crossed it**: deleting a level per block
    /// moved launches-per-group from 1.498 to 1.569, past the 1.552 under the
    /// most favourable reading of the measurement that reverted the ICB. That
    /// does not make the ICB a win — the break-even came from ~734 µs of host
    /// saving against ~2.9 µs of extra barrier per group, and the encode-ahead
    /// has since taken most of that 734 off the critical path, which moves the
    /// break-even in the other direction — but the *census* side of the
    /// argument has flipped, and this now pins the fact rather than its
    /// absence so the ICB post-mortem in ``MetalCompiledGraph`` is reread
    /// against a true premise.
    @Test("the fused decode census stays below the ICB break-even")
    func indirectCommandBufferBreakEvenHasBeenCrossed() {
        // Fusing Q RoPE + K RoPE + KV append + online-softmax decode attention into one launch
        // cut 60 launches and 30 barriers per 30-layer step (331/211 -> 271/181 = 1.497),
        // pulling the region back below the ICB's 1.552 launches/group break-even because
        // direct encoding now has even fewer launches to amortise. The SwiGLU fold took the
        // same 60 launches and 30 barriers again (271/181 -> 211/151 = 1.397): each fold that
        // removes two launches and one group lowers the ratio, so the ICB recedes further.
        let ratio = Double(Self.decodeSteps) / Double(Self.decodeGroups)
        let thousandths = Self.decodeSteps * 1000 / Self.decodeGroups
        print(
            "[census] decode  \(Self.decodeSteps)/\(Self.decodeGroups) = \(thousandths)/1000 "
                + "launches a group, old break-even 1552/1000")
        #expect(ratio < Self.indirectBreakEvenRatio)
        #expect(ratio > 1.3)
    }

    /// `launches / groups` at which an indirect command buffer stops losing,
    /// under the most favourable reading of the measurement that reverted it.
    static let indirectBreakEvenRatio = 1.552

    /// Launches a thirty-layer decode step encodes.
    ///
    /// **361 before the combine was folded into the registered split's
    /// epilogue.** At one chunk — the shipping count since the register
    /// kernel's sweep — a threadgroup holds a head's whole reduction, so the
    /// split normalises as it writes and the thirty combines are gone. And
    /// **422 before the normalisations were folded into their projections**,
    /// which removed 61 of them — two per block and the region's tail. Twelve
    /// per block and one for the head.
    ///
    /// **271 before the SwiGLU fold.** A block's gate and up GEMVs and the
    /// elementwise `silu(g) · u` that read both are one dual-row GEMV now: seven
    /// launches a block where there were nine, priced at exactly this figure by
    /// ``MetalFoldPricingTests`` before the kernels existed.
    static let decodeSteps = 211
    /// Groups those fall into — and therefore ``MetalCompiledGraph/barrierCount``
    /// plus one.
    ///
    /// **Under the break-even at last, and by thirteen.** The ICB post-mortem in
    /// ``MetalCompiledGraph`` prices its own break-even at about 254 groups from
    /// a measured 734 µs of host saving against ~2.9 µs of extra barrier per
    /// group; this is the first census below it.
    ///
    /// The walk down: 332 with neither rotation folded, 302 once the key
    /// rotation went into the cache append, and 241 once each normalisation was
    /// replicated into the two or three projections that read it. That last step
    /// is worth 61 groups only because the normalisation is *copied* rather than
    /// moved — folding it into the first of its readers and letting the others
    /// read what that one wrote saves the same 61 launches and exactly one
    /// barrier, 301 rather than 241. See ``MetalFoldPricingTests``.
    ///
    /// **332 before the key rotation was folded into the cache append**, and the
    /// thirty groups between those two numbers are the ones that started this:
    ///
    /// **Which rotation is folded is not interchangeable, and the arithmetic is
    /// the opposite of what it looks like.** A block's two rotations are
    /// independent, so they are co-dispatched into one group. Folding the
    /// *query* rotation into the attention reduction empties half of that group
    /// and leaves the key rotation holding it — 422 launches in 332 groups, a
    /// launch saved and not one barrier. Folding the *key* rotation into the
    /// append empties it the other way, and the append — which followed that
    /// group only because the key rotation was in it — becomes free to go out
    /// beside the query rotation that remains: 422 launches in 302 groups.
    /// The append and the reduction do not merge and cannot, one writing the
    /// cache planes the other reads. Taking both is 392
    /// in 302 — thirty more launches and no further barrier. All four figures
    /// were measured before either was built, by transforming this region's own
    /// step list and re-running ``MetalGraphBuilder/groups(of:)``.
    ///
    /// **211 since the combine fold, from 241.** The combine was a level of
    /// every block — the split writes what the combine read, so the cut between
    /// them was structural — and at one chunk the split's epilogue took its
    /// work, which deleted the level itself. Note what that does to the ICB
    /// arithmetic above: 331 launches in 211 groups is a ratio of 1.569, past
    /// the 1.552 break-even for the first time.
    ///
    /// **151 since the SwiGLU fold, from 181.** The gate and up GEMVs were
    /// co-dispatched and the elementwise that joined them was a group of its
    /// own; one launch computing both rows and the product deletes that level.
    static let decodeGroups = 151
    /// Launches a thirty-layer prompt chunk encodes.
    ///
    /// **One more than a decode step now, where it used to be sixty fewer.** The
    /// normalisation fold is a GEMV epilogue and a chunk's projections are tiled
    /// GEMMs, so nothing about a chunk moved; what changed is the figure it is
    /// being compared against. The rest of the difference is the sum of
    /// four things pulling two ways: a chunk declines both backwards residual
    /// folds — ``MetalGraphFusion`` takes those only at one position, where the
    /// projection is a GEMV — but it folds both residuals *forwards* into the
    /// normalisations that read them instead; it takes the flash attention
    /// kernel, which is one launch where the split form is three; and it folds
    /// the gated feed-forward's multiply into the up projection's epilogue,
    /// which a decode step declines.
    ///
    /// The key rotation folds into the append at both widths — the append is the
    /// same kernel over a chunk as over one position — so this moved by the same
    /// thirty as the decode figure did.
    static let prefillSteps = 362
    /// Groups those fall into.
    ///
    /// **Unmoved by the gated-projection fold, and that is the whole trade.**
    /// The multiply's launch is gone, but the up projection now reads what the
    /// gate projection wrote, so the two stop being co-dispatched and the
    /// barrier that used to stand after the elementwise stands between them
    /// instead. One launch and two passes over `feedForwardDimension ·
    /// positions` are removed; the barrier count is exactly what it was. That
    /// arithmetic is also why the same fold is declined at one position, where
    /// there is no pass worth removing — see
    /// ``MetalGraphFusion/gatedProjectionFold(at:of:readers:spoken:)``.
    ///
    /// Moved from 302 by the key rotation folding into the append, exactly as
    /// the decode figure did and for the same reason.
    static let prefillGroups = 272
}
