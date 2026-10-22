import Testing

import func Foundation.pow

@testable import BasaltCore

/// A speculative decoder that changes the output distribution is a bug, not an
/// optimisation — so the acceptance rule gets the strongest proof this suite can
/// give it, in three independent forms:
///
/// 1. **The identity, evaluated exactly.** For concrete `p` and `q` the emission
///    probability of every token is computed term by term and compared against
///    `p`. This is the theorem itself, checked numerically rather than a
///    consequence of it.
/// 2. **A draw, counted.** The rule is run a hundred thousand times and the
///    histogram is compared against `p`. Slower and weaker, and it catches the
///    thing the algebra cannot: a rule implemented differently from the one the
///    algebra describes.
/// 3. **Degeneracy.** Greedy is a special case of the same rule, and it must
///    come out deterministic rather than merely correct on average.
@Suite("Speculative sampling")
struct SpeculativeSamplingTests {
    // MARK: - Fixtures

    /// A reproducible distribution over `size` tokens, deliberately uneven.
    private func distribution(size: Int, seed: UInt64, sharpness: Double = 1) -> [Float] {
        var generator = SeededGenerator(seed: seed)
        var weights = [Double](repeating: 0, count: size)
        for index in 0 ..< size {
            // Raised to a power so the mass concentrates the way a real logit
            // row's does: a handful of plausible tokens and a long tail. A
            // uniform fixture would make the acceptance ratio near 1 everywhere
            // and hide exactly the branch that matters.
            weights[index] = pow(generator.uniform(), sharpness)
        }
        let total = weights.reduce(0, +)
        return weights.map { Float($0 / total) }
    }

    /// The probability the rule emits each token, computed from the rule's own
    /// definition rather than observed.
    ///
    /// `P(y) = Σₓ q[x]·accept(x)·[x = y] + (Σₓ q[x]·(1 - accept(x)))·residual[y]`
    private func emissionProbabilities(draft: [Float], target: [Float]) -> [Float] {
        let residual = residualDistribution(draft: draft, target: target)
        var rejection = 0.0
        var emission = [Double](repeating: 0, count: target.count)
        for token in 0 ..< target.count {
            let q = Double(draft[token])
            let p = Double(target[token])
            let accept = q > 0 ? Swift.min(1, p / q) : (p > 0 ? 1 : 0)
            emission[token] += q * accept
            rejection += q * (1 - accept)
        }
        for token in 0 ..< target.count {
            emission[token] += rejection * Double(residual[token])
        }
        return emission.map(Float.init)
    }

    // MARK: - 1. The identity

    @Test(arguments: [1, 2, 3, 4, 5, 6, 7, 8])
    func `the emitted distribution is the target's, exactly`(seed: Int) throws {
        // The theorem. Two independently drawn distributions over a vocabulary
        // large enough to have a tail, and the emission probability of every
        // single token must equal the target's probability for it — not close
        // on average, not close in total variation, equal token by token to
        // within fp32.
        let size = 512
        let draft = distribution(size: size, seed: UInt64(seed), sharpness: 2)
        let target = distribution(size: size, seed: UInt64(seed) &+ 1000, sharpness: 3)
        let emission = emissionProbabilities(draft: draft, target: target)

        var worst: Double = 0
        for token in 0 ..< size {
            worst = Swift.max(worst, Swift.abs(Double(emission[token] - target[token])))
        }
        #expect(worst < 1e-6, "worst per-token deviation \(worst) at seed \(seed)")

        // Non-vacuity: the two models must actually disagree, or the identity
        // is being checked on a case where every rule agrees.
        var divergence: Double = 0
        for token in 0 ..< size {
            divergence += Swift.abs(Double(draft[token] - target[token]))
        }
        #expect(divergence > 0.2, "the fixture's two distributions are too similar to test")
    }

    @Test func `replacing the residual with the target's own distribution breaks it`() throws {
        // The negative control, and the reason the residual cannot be
        // simplified away. Sampling a rejection from `p` directly leaves the
        // accepted term intact and double-counts the mass the draft already
        // proposed, so the result is provably *not* `p`. If this test ever
        // passed, the one above would be proving nothing.
        let size = 128
        let draft = distribution(size: size, seed: 21, sharpness: 2)
        let target = distribution(size: size, seed: 22, sharpness: 3)

        var rejection = 0.0
        var emission = [Double](repeating: 0, count: size)
        for token in 0 ..< size {
            let q = Double(draft[token])
            let p = Double(target[token])
            let accept = q > 0 ? Swift.min(1, p / q) : 0
            emission[token] += q * accept
            rejection += q * (1 - accept)
        }
        // The tempting shortcut: draw the replacement from `p`.
        for token in 0 ..< size { emission[token] += rejection * Double(target[token]) }

        var worst = 0.0
        for token in 0 ..< size {
            worst = Swift.max(worst, Swift.abs(emission[token] - Double(target[token])))
        }
        #expect(worst > 1e-3, "the shortcut happened to be correct, so the control is void")
    }

    // MARK: - 2. The draw

    @Test func `a hundred thousand draws land where the target says they should`() throws {
        // What the algebra cannot check: that the code implements the rule the
        // algebra describes. Small vocabulary so each bin gets enough mass for
        // the sampling error to be tighter than the effect being measured.
        let size = 8
        let draft = distribution(size: size, seed: 31, sharpness: 2)
        let target = distribution(size: size, seed: 32, sharpness: 2)
        let trials = 100_000

        var generator = SeededGenerator(seed: 99)
        var histogram = [Int](repeating: 0, count: size)
        for _ in 0 ..< trials {
            let proposed = SamplingPolicy.draw(from: draft, using: &generator)
            switch verifySpeculativeProposal(
                proposed, draft: draft, target: target, using: &generator)
            {
                case .accepted: histogram[proposed] += 1
                case .rejected(let replacement): histogram[replacement] += 1
            }
        }

        for token in 0 ..< size {
            let observed = Double(histogram[token]) / Double(trials)
            let expected = Double(target[token])
            // Three standard errors of a binomial with this many trials, plus a
            // floor so a near-zero bin is not held to an impossible standard.
            let tolerance = 3 * (expected * (1 - expected) / Double(trials)).squareRoot() + 1e-4
            #expect(
                Swift.abs(observed - expected) < tolerance,
                "token \(token): drew \(observed), target says \(expected)")
        }
    }

    @Test func `the acceptance rate is what the two distributions predict`() throws {
        // The other half of the claim: exactness costs nothing in *speed* terms
        // that the distributions do not already imply. The expected acceptance
        // rate is the overlap Σ min(p, q), and a rule that accepted more than
        // that would be emitting the draft's tokens rather than the target's.
        let size = 16
        let draft = distribution(size: size, seed: 41, sharpness: 2)
        let target = distribution(size: size, seed: 42, sharpness: 2)
        var overlap = 0.0
        for token in 0 ..< size {
            overlap += Swift.min(Double(draft[token]), Double(target[token]))
        }

        var generator = SeededGenerator(seed: 7)
        var accepted = 0
        let trials = 50_000
        for _ in 0 ..< trials {
            let proposed = SamplingPolicy.draw(from: draft, using: &generator)
            if case .accepted = verifySpeculativeProposal(
                proposed, draft: draft, target: target, using: &generator)
            {
                accepted += 1
            }
        }
        let observed = Double(accepted) / Double(trials)
        #expect(Swift.abs(observed - overlap) < 0.01, "accepted \(observed), overlap \(overlap)")
    }

    // MARK: - 3. Degeneracy

    @Test func `greedy accepts exactly when the two models agree, and never guesses`() throws {
        // Greedy is the same rule with one-hot distributions, and it must come
        // out fully deterministic — no coin, no residual draw — or the
        // token-for-token equivalence the decoder claims cannot hold.
        let logits: [Float] = [0.1, 5.0, 0.2, 3.0]
        let target = SamplingPolicy.greedy.distribution(from: logits)
        #expect(target == [0, 1, 0, 0])

        // The draft agrees: accepted, whatever the random stream does.
        for seed in UInt64(0) ..< 32 {
            var generator = SeededGenerator(seed: seed)
            #expect(
                verifySpeculativeProposal(1, draft: target, target: target, using: &generator)
                    == .accepted)
        }
        // The draft disagrees: rejected, and replaced by the target's own
        // choice rather than by anything drawn.
        let disagreeing = SamplingPolicy.greedy.distribution(from: [9.0, 5.0, 0.2, 3.0])
        for seed in UInt64(0) ..< 32 {
            var generator = SeededGenerator(seed: seed)
            #expect(
                verifySpeculativeProposal(0, draft: disagreeing, target: target, using: &generator)
                    == .rejected(replacement: 1))
        }
    }

    @Test func `two identical models accept everything`() throws {
        // The upper bound on speculation's value, and a sanity check on the
        // ratio: when the draft *is* the target, every proposal has ratio 1 and
        // the whole round is accepted. A rule that ever rejected here would be
        // throwing away free tokens.
        let same = distribution(size: 64, seed: 51, sharpness: 2)
        var generator = SeededGenerator(seed: 3)
        for _ in 0 ..< 2000 {
            let proposed = SamplingPolicy.draw(from: same, using: &generator)
            #expect(
                verifySpeculativeProposal(
                    proposed, draft: same, target: same, using: &generator) == .accepted)
        }
    }

    @Test func `a proposal the target gives no mass to is never accepted`() throws {
        // The safety property underneath exactness: speculation may not widen
        // the target's support. A draft that proposes a token the target has
        // ruled out must have it rejected every time, not merely usually.
        var target = [Float](repeating: 0, count: 8)
        target[3] = 0.5
        target[4] = 0.5
        var draft = [Float](repeating: 0.125, count: 8)
        draft[7] = 0.125

        for seed in UInt64(0) ..< 64 {
            var generator = SeededGenerator(seed: seed)
            let verdict = verifySpeculativeProposal(
                7, draft: draft, target: target, using: &generator)
            #expect(verdict != .accepted)
            if case .rejected(let replacement) = verdict {
                #expect(replacement == 3 || replacement == 4)
            }
        }
    }

    // MARK: - The residual itself

    @Test func `the residual is a distribution, and it is the positive part`() throws {
        let draft = distribution(size: 32, seed: 61, sharpness: 2)
        let target = distribution(size: 32, seed: 62, sharpness: 3)
        let residual = residualDistribution(draft: draft, target: target)

        #expect(Swift.abs(residual.reduce(0, +) - 1) < 1e-5)
        #expect(residual.allSatisfy { $0 >= 0 })
        // Where the target wants less than the draft offered, the residual is
        // exactly zero — that mass was already covered by acceptance.
        for token in 0 ..< 32 where target[token] <= draft[token] {
            #expect(residual[token] == 0)
        }
    }

    @Test func `identical distributions leave no residual, and the fallback is total`() throws {
        // Unreachable through a rejection, because identical models accept with
        // certainty — but the function has to stay total, so the degenerate case
        // returns the target rather than a zero vector or a division by zero.
        let same = distribution(size: 16, seed: 71)
        #expect(residualDistribution(draft: same, target: same) == same)
    }
}
