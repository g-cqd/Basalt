import BasaltCore
import BasaltFormats
import Foundation
import Testing

@testable import BasaltBackends

/// Speculation is only worth having if it is *free* — if the tokens that come
/// out are the tokens the target model alone would have produced. This suite
/// proves that on a real checkpoint rather than on a fixture, which is the only
/// place the cache rollback, the position bookkeeping and the causal masking of
/// a batched verification are all exercised at once.
///
/// The unit-level proof of the acceptance rule lives in `BasaltCoreTests`. What
/// is proved here is everything around it.
@Suite("Speculative decoding")
struct SpeculativeDecodingTests {
    // MARK: - Fixtures

    private func dispatcher() -> BackendDispatcher {
        let (sut, _) = BackendDispatcher.discovering([ReferenceBackend.self, SMEBackend.self])
        return sut
    }

    private func model(_ quantisation: String, layers: Int? = nil) throws -> LanguageModel {
        let url = try ModelFixtures.require(ModelFixtures.gguf(quantisation), "download")
        let weights = try ModelLoader(formats: [GGUFFormat.self, MLXFormat.self]).load(at: url)
        return try LanguageModel(
            weights: weights, dispatcher: dispatcher(), layerCount: layers)
    }

    private func cache(
        for model: LanguageModel, capacity: Int = 96,
        storage: QuantisationScheme = .none(.float16)
    ) throws -> InMemoryKeyValueCache {
        try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: model.architecture, capacity: capacity, storage: storage,
                budgetBytes: 1 << 30))
    }

    /// A policy that always proposes `length`, for the tests that need the
    /// draft length pinned rather than adapted.
    private func fixedLength(_ length: Int) -> DraftLengthPolicy {
        // Zero marginal and draft cost makes the model's optimum the ceiling,
        // so the ceiling is what gets used on every round.
        DraftLengthPolicy(
            maximumDraftLength: length, targetFixedCost: 1, targetMarginalCost: 0,
            draftCost: 0, acceptanceRate: 0.99)
    }

    /// Token identifiers that exist in the 49152-entry vocabulary and read as
    /// ordinary text rather than as control tokens.
    private let prompt = [504, 314, 1401, 322, 260, 1234]

    // MARK: - The equivalence proof

    @Test(arguments: [1, 2, 4, 7])
    func `greedy speculation emits exactly what plain decode emits`(draftLength: Int) throws {
        // The claim, checked the only way that admits no argument: the same
        // model, the same prompt, the same policy, and the two token sequences
        // compared element by element. Under greedy nothing in a speculative
        // round is random — the acceptance probability is 0 or 1 and the
        // residual is a one-hot — so anything short of identity is a bug in the
        // rollback, the positions, or the causal offset of a batched verify.
        //
        // Four draft lengths because the failure modes differ: at 1 the cache
        // rolls back by at most one position, and at 7 a rejection at the first
        // proposal discards six.
        let target = try model("Q8_0")
        let draft = try model("Q8_0", layers: 4)

        let baseline = try target.generate(
            prompt: prompt, maximumTokens: 12, cache: try cache(for: target))

        let sut = try SpeculativeDecoder(
            draft: draft, target: target, policy: .greedy,
            draftLength: fixedLength(draftLength))
        let speculative = try sut.generate(
            prompt: prompt, maximumTokens: 12,
            draftCache: try cache(for: draft), targetCache: try cache(for: target))

        #expect(speculative.tokens == baseline.tokens, "draft length \(draftLength)")
        // Non-vacuity: a run that emitted nothing, or that the draft happened to
        // get entirely right, would prove much less.
        #expect(baseline.tokens.count == 12)
        #expect(speculative.counters.proposedCount > 0)
        #expect(
            speculative.counters.acceptedCount < speculative.counters.proposedCount,
            "the draft was never wrong, so the rejection path is untested")
    }

    @Test func `a draft that is pure noise still emits exactly what plain decode emits`() throws {
        // The strongest form of the claim, because it removes the possibility
        // that agreement came from the draft being good. A one-block draft
        // proposes very nearly garbage; every proposal should be rejected and
        // the output should be unchanged, at the cost of speed and nothing else.
        let target = try model("Q8_0")
        let noise = try model("Q8_0", layers: 1)

        let baseline = try target.generate(
            prompt: prompt, maximumTokens: 8, cache: try cache(for: target))
        let sut = try SpeculativeDecoder(
            draft: noise, target: target, policy: .greedy, draftLength: fixedLength(5))
        let speculative = try sut.generate(
            prompt: prompt, maximumTokens: 8,
            draftCache: try cache(for: noise), targetCache: try cache(for: target))

        #expect(speculative.tokens == baseline.tokens)
        // Every round still emits at least the bonus token, so a hopeless draft
        // costs time and never correctness — and never deadlocks.
        #expect(speculative.tokens.count == 8)
    }

    @Test func `a draft identical to the target accepts nearly everything`() throws {
        // The other end of the range, and the check that the acceptance path is
        // reachable at all: drafting with the target itself must accept every
        // proposal, so the round emits k + 1 tokens for one pass over the
        // weights. Any rejection here would mean the batched verification and
        // the incremental draft disagree about their own arithmetic.
        let target = try model("Q8_0")
        let sut = try SpeculativeDecoder(
            draft: target, target: target, policy: .greedy, draftLength: fixedLength(4))
        let speculative = try sut.generate(
            prompt: prompt, maximumTokens: 9,
            draftCache: try cache(for: target), targetCache: try cache(for: target))

        let rate = try #require(speculative.acceptanceRate)
        #expect(rate > 0.9, "self-drafting accepted only \(rate)")
        // Which is the whole point: fewer passes over the weights than tokens.
        #expect(speculative.tokensPerTargetForward > 2)

        let baseline = try target.generate(
            prompt: prompt, maximumTokens: 9, cache: try cache(for: target))
        #expect(speculative.tokens == baseline.tokens)
        #expect(baseline.tokensPerForward == 1)
    }

    // MARK: - The rollback

    @Test func `both caches end each round holding exactly the accepted prefix`() throws {
        // The invariant a rejection has to restore. A cache left one position
        // long carries a token the model never emitted into every later
        // attention, which produces fluent output that is wrong — the failure
        // nothing downstream can detect. Checked by length rather than by
        // output, because by the time the output is wrong the cause is gone.
        let target = try model("Q8_0")
        let draft = try model("Q8_0", layers: 4)
        let targetCache = try cache(for: target)
        let draftCache = try cache(for: draft)

        let sut = try SpeculativeDecoder(
            draft: draft, target: target, policy: .greedy, draftLength: fixedLength(4))
        let result = try sut.generate(
            prompt: prompt, maximumTokens: 10,
            draftCache: draftCache, targetCache: targetCache)

        // The target holds every token but the last emitted one: that token is
        // either a replacement or the bonus, and neither has been run through
        // the model yet.
        let expected = prompt.count + result.tokens.count - 1
        #expect(targetCache.length(ofLayer: 0) == expected)
        // The draft is *at most* as far along, and exactly one short whenever
        // the last round accepted every proposal — because the draft never runs
        // its own final proposal, only proposes it. Asserting equality here
        // would be asserting that the draft did work it has no reason to do.
        #expect(draftCache.length(ofLayer: 0) <= expected)
        #expect(draftCache.length(ofLayer: 0) >= expected - 1)
        // No layer may disagree with another, which is what a partial rollback
        // looks like from the outside.
        for layer in 0 ..< draft.layerCount {
            #expect(draftCache.length(ofLayer: layer) == draftCache.length(ofLayer: 0))
        }
        for layer in 0 ..< target.layerCount {
            #expect(targetCache.length(ofLayer: layer) == expected)
        }
    }

    @Test func `a rejected round leaves the target cache exactly where plain decode would`()
        throws
    {
        // The same invariant stated against the reference rather than against
        // arithmetic: after generating n tokens, the two caches must hold the
        // same number of positions, or one of them has been attending over a
        // different past.
        let target = try model("Q8_0")
        let draft = try model("Q8_0", layers: 2)
        let plainCache = try cache(for: target)
        let speculativeCache = try cache(for: target)

        _ = try target.generate(prompt: prompt, maximumTokens: 6, cache: plainCache)
        let sut = try SpeculativeDecoder(
            draft: draft, target: target, policy: .greedy, draftLength: fixedLength(3))
        _ = try sut.generate(
            prompt: prompt, maximumTokens: 6,
            draftCache: try cache(for: draft), targetCache: speculativeCache)

        // Neither has run the last emitted token — plain decode emits it from
        // the pass that ended, and speculation from a verification row — so both
        // hold exactly the same number of positions. Speculation having written
        // and rolled back several more along the way leaves no trace, which is
        // the property this test exists for.
        #expect(plainCache.length(ofLayer: 0) == prompt.count + 6 - 1)
        #expect(speculativeCache.length(ofLayer: 0) == plainCache.length(ofLayer: 0))
    }

    // MARK: - Refusals

    @Test func `a draft with a different vocabulary is refused at construction`() throws {
        // A draft that cannot name the same tokens as the target cannot propose
        // to it. Caught where the pair is formed, because the alternative is an
        // acceptance rate that collapses for reasons no counter explains.
        let target = try model("Q8_0")
        let mismatched = try #require(ModelFixtures.mlxDirectory, "no MLX model in the HF cache")
        let other = try LanguageModel(
            weights: try ModelLoader(formats: [GGUFFormat.self, MLXFormat.self])
                .load(at: mismatched),
            dispatcher: dispatcher())
        try #require(
            other.architecture.vocabularySize != target.architecture.vocabularySize)

        #expect(
            throws: EngineError.shapeMismatch(
                expected: [target.architecture.vocabularySize],
                actual: [other.architecture.vocabularySize])
        ) {
            try SpeculativeDecoder(
                draft: other, target: target, draftLength: fixedLength(2))
        }
    }

    @Test func `an empty prompt is refused rather than sampled from nothing`() throws {
        let target = try model("Q8_0", layers: 1)
        let sut = try SpeculativeDecoder(
            draft: target, target: target, draftLength: fixedLength(2))
        #expect(throws: EngineError.shapeMismatch(expected: [1], actual: [0])) {
            try sut.generate(
                prompt: [], maximumTokens: 4,
                draftCache: try cache(for: target), targetCache: try cache(for: target))
        }
    }

    @Test func `a stop token ends the generation without overrunning`() throws {
        // Speculation emits in bursts, so a stop token can arrive in the middle
        // of an accepted run. The generation must end there rather than after
        // the rest of the burst.
        let target = try model("Q8_0")
        let baseline = try target.generate(
            prompt: prompt, maximumTokens: 6, cache: try cache(for: target))
        let stop = try #require(baseline.tokens.dropFirst().first)

        let sut = try SpeculativeDecoder(
            draft: target, target: target, policy: .greedy, draftLength: fixedLength(4))
        let speculative = try sut.generate(
            prompt: prompt, maximumTokens: 6,
            draftCache: try cache(for: target), targetCache: try cache(for: target),
            stopTokens: [stop])
        #expect(speculative.tokens.last == stop)
        #expect(speculative.tokens.count <= 6)
    }
}
