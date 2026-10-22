import Testing

@testable import BasaltCore

/// A fixed draft length is right at exactly one acceptance rate and wrong
/// everywhere else, and the acceptance rate is a property of the *text*. So the
/// policy is an optimisation over a cost model, and what these tests check is
/// that the optimisation has the properties the model implies — above all that
/// it can return zero, because a bad `k` is genuinely worse than not
/// speculating.
@Suite("Draft length policy")
struct DraftLengthPolicyTests {
    /// A backend where verifying an extra position is nearly free — the
    /// bandwidth-bound regime speculation is designed for, where the target
    /// reads its weights once whatever `k` is.
    private func bandwidthBound(
        acceptanceRate: Double, draftCost: Double = 0.1, maximum: Int = 8
    ) -> DraftLengthPolicy {
        DraftLengthPolicy(
            maximumDraftLength: maximum, targetFixedCost: 1.0, targetMarginalCost: 0.02,
            draftCost: draftCost, acceptanceRate: acceptanceRate)
    }

    /// A backend where arithmetic dominates, so each verified position costs a
    /// large fraction of a whole pass. This is the scalar oracle's regime, and
    /// speculation should mostly decline to run in it.
    private func computeBound(acceptanceRate: Double) -> DraftLengthPolicy {
        DraftLengthPolicy(
            maximumDraftLength: 8, targetFixedCost: 0.20, targetMarginalCost: 0.14,
            draftCost: 0.11, acceptanceRate: acceptanceRate)
    }

    // MARK: - The expected haul

    @Test func `expected tokens is the geometric sum, bonus token included`() {
        // A round emits the accepted prefix plus one token the verification pass
        // produced for free, so even a wholly rejected round emits one. That is
        // why speculation can never yield fewer tokens per round than plain
        // decode, and it is the term a model that forgot the bonus would miss.
        let sut = bandwidthBound(acceptanceRate: 0.5)
        #expect(sut.expectedTokens(forDraftLength: 0) == 1)
        #expect(Swift.abs(sut.expectedTokens(forDraftLength: 1) - 1.5) < 1e-12)
        #expect(Swift.abs(sut.expectedTokens(forDraftLength: 2) - 1.75) < 1e-12)
        #expect(Swift.abs(sut.expectedTokens(forDraftLength: 3) - 1.875) < 1e-12)
    }

    @Test func `a draft that is never accepted still emits one token a round`() {
        let sut = bandwidthBound(acceptanceRate: 0)
        for length in 0 ... 8 {
            #expect(sut.expectedTokens(forDraftLength: length) == 1)
        }
    }

    @Test func `a perfect draft emits every proposal plus the bonus`() {
        // The closed form divides by `1 - α` and loses every significant digit
        // here, which is exactly the regime a good draft model is in — so the
        // sum is taken directly and this is the test that says why.
        let sut = bandwidthBound(acceptanceRate: 1)
        #expect(sut.expectedTokens(forDraftLength: 5) == 6)
        let almost = bandwidthBound(acceptanceRate: 0.999)
        #expect(almost.expectedTokens(forDraftLength: 5) > 5.98)
    }

    // MARK: - Choosing k

    @Test func `speculation turns itself off when the draft is not cheap enough`() {
        // The answer a heuristic ladder cannot express, and the one that matters
        // most. A draft costing more than a whole target step can never pay,
        // whatever the acceptance rate — even a perfect one.
        let sut = DraftLengthPolicy(
            targetFixedCost: 1.0, targetMarginalCost: 0.02, draftCost: 1.5,
            acceptanceRate: 1.0)
        #expect(sut.draftLength == 0)
        #expect(
            sut.expectedSeconds(forDraftLength: 0) == 1.02,
            "k = 0 must cost exactly one plain decode step")
    }

    @Test func `a draft costing exactly the target's fixed cost is neutral, and ties go to zero`() {
        // The knife edge, and the reason the search compares with a margin
        // rather than with a bare `>`.
        //
        // Solving `(k+1) / (F + M(k+1) + kD)` for independence of `k` at a
        // perfect acceptance rate gives `D = F` — the *fixed* cost, not a whole
        // step, because the marginal term is charged to the target whether the
        // position came from a draft or not. At that point predicted throughput
        // is algebraically identical at every length: each extra token bought
        // costs exactly what it yields. Comparing raw doubles there picks
        // whichever length happens to round up, which would have the policy
        // drafting several tokens for no predicted gain at all.
        let sut = DraftLengthPolicy(
            targetFixedCost: 1.0, targetMarginalCost: 0.02, draftCost: 1.0,
            acceptanceRate: 1.0)
        let plain = sut.expectedTokens(forDraftLength: 0) / sut.expectedSeconds(forDraftLength: 0)
        for length in 1 ... 8 {
            let rate =
                sut.expectedTokens(forDraftLength: length)
                / sut.expectedSeconds(forDraftLength: length)
            #expect(Swift.abs(rate - plain) < 1e-9, "length \(length) is meant to be neutral")
        }
        #expect(sut.draftLength == 0)
    }

    @Test func `speculation turns itself off when the text is not being drafted well`() {
        #expect(bandwidthBound(acceptanceRate: 0.0).draftLength == 0)
        #expect(bandwidthBound(acceptanceRate: 0.05).draftLength == 0)
    }

    @Test func `a cheap draft on predictable text proposes several tokens`() {
        let sut = bandwidthBound(acceptanceRate: 0.9)
        #expect(sut.draftLength >= 4)
        // And doing so must actually beat plain decode, or choosing it is a bug
        // in the search rather than in the model.
        let speculating =
            sut.expectedTokens(forDraftLength: sut.draftLength)
            / sut.expectedSeconds(forDraftLength: sut.draftLength)
        let plain = sut.expectedTokens(forDraftLength: 0) / sut.expectedSeconds(forDraftLength: 0)
        #expect(speculating > plain)
    }

    @Test func `the chosen length never predicts worse than plain decode`() {
        // The safety property that makes the policy fit to leave switched on:
        // `k = 0` is always a candidate and is exactly plain decode, so the
        // maximum can never be below it. Swept across the whole range of rates
        // and both cost regimes.
        for rate in stride(from: 0.0, through: 1.0, by: 0.05) {
            for sut in [bandwidthBound(acceptanceRate: rate), computeBound(acceptanceRate: rate)] {
                let chosen =
                    sut.expectedTokens(forDraftLength: sut.draftLength)
                    / sut.expectedSeconds(forDraftLength: sut.draftLength)
                let plain =
                    sut.expectedTokens(forDraftLength: 0)
                    / sut.expectedSeconds(forDraftLength: 0)
                #expect(chosen >= plain - 1e-12, "rate \(rate) chose \(sut.draftLength)")
            }
        }
    }

    @Test func `a better draft is never given a shorter length`() {
        // Monotonicity in the acceptance rate. Not required by the arithmetic
        // in general, but true for this model, and a violation would mean the
        // search is finding a local maximum rather than the maximum.
        var previous = 0
        for rate in stride(from: 0.0, through: 1.0, by: 0.02) {
            let chosen = bandwidthBound(acceptanceRate: rate).draftLength
            #expect(chosen >= previous, "rate \(rate) chose \(chosen) after \(previous)")
            previous = chosen
        }
        #expect(previous > 0)
    }

    @Test func `a costlier verification is given a shorter length`() {
        // The term that decides everything, isolated. On a bandwidth-bound
        // backend an extra verified position is nearly free and the policy
        // drafts long; as the marginal cost rises towards a whole pass, it
        // shortens and then stops.
        var previous = Int.max
        for marginal in [0.01, 0.05, 0.1, 0.2, 0.4, 0.8] {
            let sut = DraftLengthPolicy(
                targetFixedCost: 1.0, targetMarginalCost: marginal, draftCost: 0.1,
                acceptanceRate: 0.85)
            #expect(sut.draftLength <= previous, "marginal \(marginal)")
            previous = sut.draftLength
        }
    }

    @Test func `the compute-bound regime declines to speculate at a realistic rate`() {
        // The measured numbers from this machine's scalar oracle: a target pass
        // costs 0.20 s before any position is verified and 0.14 s for each one,
        // and a four-block draft costs 0.11 s. A prefix draft of a 30-block
        // model does not agree with it 80% of the time, so the policy correctly
        // declines — which is the honest answer for this backend rather than a
        // failure of the policy.
        #expect(computeBound(acceptanceRate: 0.3).draftLength == 0)
        #expect(computeBound(acceptanceRate: 0.5).draftLength == 0)
        // It would speculate if the draft were good enough, so the zero above
        // is a judgement and not an inability.
        #expect(computeBound(acceptanceRate: 0.95).draftLength > 0)
    }

    @Test func `the ceiling bounds the answer without being the answer`() {
        // At a rate of 0.9 the optimum is interior — around nine — so raising
        // the ceiling past it stops changing the answer. That is what makes the
        // ceiling a safety bound rather than the policy: it only binds when the
        // estimate says longer is genuinely better, which at 0.99 it does all
        // the way out.
        let bounded = bandwidthBound(acceptanceRate: 0.9, maximum: 3)
        #expect(bounded.draftLength == 3)
        let unbounded = bandwidthBound(acceptanceRate: 0.9, maximum: 32)
        #expect(unbounded.draftLength > 3)
        #expect(unbounded.draftLength < 32, "the optimum should be interior, not the ceiling")
        #expect(
            bandwidthBound(acceptanceRate: 0.9, maximum: 64).draftLength
                == unbounded.draftLength)
    }

    // MARK: - Adapting

    @Test func `observing a round moves the estimate toward what was seen`() {
        var sut = bandwidthBound(acceptanceRate: 0.5)
        sut.observe(accepted: 4, proposed: 4)
        #expect(sut.acceptanceRate > 0.5)
        sut.observe(accepted: 0, proposed: 4)
        #expect(sut.acceptanceRate < 0.6)
    }

    @Test func `a run of agreement converges on a high rate and a longer draft`() {
        // The behaviour the smoothing is chosen for: a few dozen tokens of
        // predictable text should be enough to notice and lengthen the draft,
        // without a single lucky round doing it.
        var sut = bandwidthBound(acceptanceRate: 0.3)
        let initial = sut.draftLength
        sut.observe(accepted: 4, proposed: 4)
        #expect(sut.draftLength <= initial + 3, "one round moved the length too far")
        for _ in 0 ..< 40 { sut.observe(accepted: 4, proposed: 4) }
        #expect(sut.acceptanceRate > 0.95)
        #expect(sut.draftLength > initial)
    }

    @Test func `a round that proposed nothing leaves the estimate alone`() {
        // Once the policy has turned speculation off it proposes nothing, so a
        // zero-proposal round must not be read as zero acceptance — that would
        // be a latch the policy could never leave.
        var sut = bandwidthBound(acceptanceRate: 0.8)
        for _ in 0 ..< 10 { sut.observe(accepted: 0, proposed: 0) }
        #expect(sut.acceptanceRate == 0.8)
    }

    @Test func `an acceptance count above what was proposed cannot inflate the estimate`() {
        var sut = bandwidthBound(acceptanceRate: 0.5)
        sut.observe(accepted: 99, proposed: 4)
        #expect(sut.acceptanceRate <= 1)
    }

    @Test func `recalibrating the costs keeps what was learned about the text`() {
        // The acceptance rate is a property of the text and the model pair; the
        // costs are a property of the machine. Measuring the second must not
        // discard the first.
        var sut = bandwidthBound(acceptanceRate: 0.5)
        for _ in 0 ..< 20 { sut.observe(accepted: 4, proposed: 4) }
        let learned = sut.acceptanceRate
        let recalibrated = sut.measuring(
            targetFixedCost: 2.0, targetMarginalCost: 0.01, draftCost: 0.05)
        #expect(recalibrated.acceptanceRate == learned)
        #expect(recalibrated.targetFixedCost == 2.0)
    }
}
