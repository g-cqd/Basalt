import Testing

@testable import BasaltCore

/// The sampler decides what the model says, so every knob here is checked for
/// the two things that actually matter: that it changes the *support* the way it
/// claims to, and that the same seed gives the same answer.
@Suite("Sampling")
struct SamplingTests {
    /// Logits whose softmax is far from uniform, which is what makes a
    /// truncation observable at all.
    private let logits: [Float] = [4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0]

    private func support(_ probabilities: [Float]) -> Set<Int> {
        Set(probabilities.indices.filter { probabilities[$0] > 0 })
    }

    @Test func `greedy is the argmax and nothing else`() {
        let sut = SamplingPolicy.greedy.distribution(from: logits)
        #expect(sut == [1, 0, 0, 0, 0, 0, 0, 0])
    }

    @Test func `a zero temperature is greedy rather than a division by zero`() {
        let sut = SamplingPolicy.configured(SamplingConfiguration(temperature: 0))
            .distribution(from: logits)
        #expect(sut == SamplingPolicy.greedy.distribution(from: logits))
    }

    @Test func `temperature flattens without reordering`() {
        let cold = SamplingPolicy.temperature(0.5).distribution(from: logits)
        let warm = SamplingPolicy.temperature(2.0).distribution(from: logits)
        // Order is a property of the logits and temperature cannot change it.
        for index in 1 ..< logits.count {
            #expect(cold[index] < cold[index - 1])
            #expect(warm[index] < warm[index - 1])
        }
        // The top token loses mass as it warms and the tail gains it, which is
        // the whole of what temperature does.
        #expect(cold[0] > warm[0])
        #expect(cold[7] < warm[7])
        #expect(abs(warm.reduce(0, +) - 1) < 1e-5)
    }

    @Test func `top-k keeps exactly k tokens and renormalises`() {
        let sut = SamplingPolicy.configured(SamplingConfiguration(topK: 3))
            .distribution(from: logits)
        #expect(support(sut) == [0, 1, 2])
        #expect(abs(sut.reduce(0, +) - 1) < 1e-5)
        // The survivors keep their *relative* odds: truncation removes tokens,
        // it does not reshape the ones it keeps.
        let full = SamplingPolicy.temperature(1).distribution(from: logits)
        #expect(abs(sut[0] / sut[1] - full[0] / full[1]) < 1e-4)
    }

    @Test func `top-p keeps the shortest prefix that reaches the mass`() {
        let full = SamplingPolicy.temperature(1).distribution(from: logits)
        // Derived from the fixture rather than hardcoded: a threshold strictly
        // between the first token's mass and the first two together must keep
        // exactly those two, whatever the numbers happen to be.
        let threshold = full[0] + full[1] / 2
        #expect(threshold > full[0])
        #expect(threshold < full[0] + full[1])
        let sut = SamplingPolicy.configured(SamplingConfiguration(topP: threshold))
            .distribution(from: logits)
        #expect(support(sut) == [0, 1])

        // And a threshold below the first token's own mass keeps only it, which
        // is the degenerate end of the same rule.
        let sharp = SamplingPolicy.configured(SamplingConfiguration(topP: full[0] / 2))
            .distribution(from: logits)
        #expect(support(sharp) == [0])
    }

    @Test func `min-p keeps what is within a factor of the best`() {
        let full = SamplingPolicy.temperature(1).distribution(from: logits)
        let floor: Float = 0.2
        let expected = Set(full.indices.filter { full[$0] >= floor * full[0] })
        let sut = SamplingPolicy.configured(SamplingConfiguration(minP: floor))
            .distribution(from: logits)
        #expect(support(sut) == expected)
        #expect(expected.count > 1, "the fixture keeps only the best token, so nothing is tested")
        #expect(expected.count < logits.count, "the fixture keeps everything")
    }

    @Test func `a truncation never empties the distribution`() {
        // Every combination of settings a caller can reach must leave something
        // to sample: a decode step handed an all-zero row has no answer, and
        // "no answer" in a generation loop is a hang.
        for k in [0, 1] {
            for p in [Float(0), 0.0001, 1] {
                for m in [Float(0.9999), 1, 2] {
                    let sut =
                        SamplingPolicy.configured(
                            SamplingConfiguration(topK: k, topP: p, minP: m)
                        )
                        .distribution(from: logits)
                    #expect(!support(sut).isEmpty, "k \(k), p \(p), m \(m) left nothing")
                    #expect(abs(sut.reduce(0, +) - 1) < 1e-4)
                }
            }
        }
    }

    @Test func `the truncations compose in the documented order`() {
        // Top-k first, then top-p over what survived. If the order were reversed
        // the p-truncation would run over the whole distribution and could keep
        // a token that k had already removed.
        let sut =
            SamplingPolicy.configured(
                SamplingConfiguration(topK: 2, topP: 0.99)
            )
            .distribution(from: logits)
        #expect(support(sut) == [0, 1])
    }

    @Test func `the same seed draws the same sequence and a different one does not`() {
        let distribution = SamplingPolicy.temperature(1.5).distribution(from: logits)
        func run(seed: UInt64) -> [Int] {
            var generator = SeededGenerator(seed: seed)
            return (0 ..< 64)
                .map { _ in
                    SamplingPolicy.draw(from: distribution, using: &generator)
                }
        }
        #expect(run(seed: 7) == run(seed: 7))
        #expect(run(seed: 7) != run(seed: 8))
    }

    // MARK: - Penalties

    @Test func `the repetition penalty pushes both signs the same way`() {
        // The bug this exists to catch: dividing a negative logit by 1.1 moves
        // it *up*, so a sign-blind implementation rewards exactly the tokens it
        // was asked to discourage. Nothing downstream would notice — the model
        // would simply repeat itself more.
        var sut: [Float] = [2.0, -2.0, 5.0]
        RepetitionPenalties(repetition: 2).apply(to: &sut, history: [0, 1])
        #expect(sut[0] == 1.0)
        #expect(sut[1] == -4.0)
        #expect(sut[2] == 5.0, "a token that never appeared must be untouched")
    }

    @Test func `frequency scales with the count and presence does not`() {
        var frequency: [Float] = [0, 0, 0]
        RepetitionPenalties(frequency: 0.5).apply(to: &frequency, history: [0, 0, 0, 1])
        #expect(frequency[0] == -1.5)
        #expect(frequency[1] == -0.5)
        #expect(frequency[2] == 0)

        var presence: [Float] = [0, 0, 0]
        RepetitionPenalties(presence: 0.5).apply(to: &presence, history: [0, 0, 0, 1])
        #expect(presence[0] == -0.5)
        #expect(presence[1] == -0.5)
    }

    @Test func `the window bounds how far back a penalty reaches`() {
        // An unbounded window makes a long conversation progressively unable to
        // say ordinary words, because after a couple of thousand tokens almost
        // everything has been used.
        var sut: [Float] = [0, 0, 0]
        RepetitionPenalties(presence: 1, window: 2).apply(to: &sut, history: [0, 1, 2, 2])
        #expect(sut[0] == 0, "a token outside the window must be untouched")
        #expect(sut[2] == -1)
    }

    @Test func `penalties off is a no-op`() {
        var sut = logits
        RepetitionPenalties.none.apply(to: &sut, history: [0, 1, 2])
        #expect(sut == logits)
        #expect(!RepetitionPenalties.none.isActive)
    }

    // MARK: - The vectorised argmax

    /// Lengths that exercise every boundary the four-lane loop has: shorter than
    /// a vector, exactly one, one past one, and a realistic vocabulary with each
    /// remainder.
    private static let widths = [0, 1, 3, 4, 5, 7, 8, 49152, 49153, 49154, 49155]

    @Test(arguments: widths)
    func `the vectorised argmax is the scalar one, index for index`(width: Int) {
        var generator = SeededGenerator(seed: 0x5EED)
        // Deliberately coarse: rounding to a few distinct values makes exact
        // ties common, which is the case the lane reduction has to get right and
        // which uniform floats would almost never produce.
        for coarseness in [1, 4, 4096] {
            let row = (0 ..< width)
                .map { _ in
                    Float((generator.next() % UInt64(coarseness)).magnitude) - Float(coarseness / 2)
                }
            #expect(
                SamplingPolicy.argmax(row) == SamplingPolicy.scalarArgmax(row),
                "width \(width), \(coarseness) distinct values")
        }
    }

    @Test func `the argmax of a row with no maximum is zero, as the loop's is`() {
        // A diverged model produces these, and `>` is false against NaN in every
        // lane — so nothing wins and the answer must still be an index.
        let allNaN = [Float](repeating: .nan, count: 49152)
        #expect(SamplingPolicy.argmax(allNaN) == 0)
        #expect(SamplingPolicy.argmax(allNaN) == SamplingPolicy.scalarArgmax(allNaN))

        // A single finite value among NaNs must still be found, wherever it sits
        // relative to the vectorised bound.
        for at in [0, 1, 4, 7, 49151] {
            var row = allNaN
            row[at] = 1
            #expect(SamplingPolicy.argmax(row) == at, "the only number is at \(at)")
        }
    }

    @Test func `a tie is broken by the lower index across lanes as within one`() {
        // 0 and 5 tie: different lanes, and the earlier index must win.
        var row = [Float](repeating: -1, count: 12)
        row[0] = 9
        row[5] = 9
        #expect(SamplingPolicy.argmax(row) == 0)
        // 6 and 10 tie: also different lanes, neither of them lane zero.
        row = [Float](repeating: -1, count: 12)
        row[10] = 9
        row[6] = 9
        #expect(SamplingPolicy.argmax(row) == 6)
    }

    @Test func `greedy picks the argmax and still advances the random stream`() {
        var viaToken = SeededGenerator(seed: 7)
        var viaDraw = SeededGenerator(seed: 7)
        let chosen = SamplingPolicy.greedy.token(from: logits, using: &viaToken)
        let drawn = SamplingPolicy.draw(
            from: SamplingPolicy.greedy.distribution(from: logits), using: &viaDraw)
        #expect(chosen == drawn, "the short path must choose what the long one chose")
        // And the two generators must be in the same place afterwards, or a
        // speculative run and a plain one diverge at the first non-greedy draw.
        #expect(viaToken.next() == viaDraw.next())
    }

    @Test(arguments: [Float(0.7), 1.0, 1.6])
    func `a temperature draw is unchanged by the short path`(temperature: Float) {
        var viaToken = SeededGenerator(seed: 11)
        var viaDraw = SeededGenerator(seed: 11)
        let policy = SamplingPolicy.temperature(temperature)
        for _ in 0 ..< 32 {
            #expect(
                policy.token(from: logits, using: &viaToken)
                    == SamplingPolicy.draw(
                        from: policy.distribution(from: logits), using: &viaDraw))
        }
    }
}
