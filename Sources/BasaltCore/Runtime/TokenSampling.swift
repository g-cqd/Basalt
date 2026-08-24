import func Foundation.expf

/// How a token is chosen from a row of logits.
///
/// Carried as a value rather than hardcoded because speculation's correctness
/// argument is stated *relative to a policy*: the accepted prefix must match
/// what the target model alone would have produced **under the same policy and
/// the same random stream**. A decoder that could not name its policy could not
/// state what it is equivalent to.
public enum SamplingPolicy: Sendable, Hashable {
    /// The highest-scoring token, ties broken by the lower identifier.
    ///
    /// Deterministic, which is what makes it the policy an equivalence test can
    /// check token for token rather than in distribution.
    case greedy

    /// Softmax at the given temperature, then a draw.
    ///
    /// - Precondition: the temperature is positive. Zero is ``greedy``, spelled
    ///   as its own case rather than as a division by zero.
    case temperature(Float)

    /// Temperature plus the truncations, in the order
    /// ``SamplingConfiguration`` documents.
    ///
    /// A case rather than a separate type applied afterwards, because
    /// speculation's correctness argument is stated relative to *the policy*:
    /// the draft and the target must truncate identically or the acceptance
    /// ratio compares two different distributions and the emitted tokens are no
    /// longer the target's. Anything a caller can turn on has to be inside
    /// ``distribution(from:)`` for that argument to hold.
    case configured(SamplingConfiguration)

    /// The distribution this policy induces over the vocabulary.
    ///
    /// Returned as an explicit probability vector rather than as a sampled
    /// token, because speculation needs the *distribution* — the acceptance test
    /// compares the draft's probability of a token against the target's, and
    /// neither is recoverable from a draw.
    ///
    /// - Parameter logits: raw scores, one per vocabulary entry.
    /// - Returns: probabilities summing to 1.
    /// - Complexity: O(*vocabulary*), two passes.
    public func distribution(from logits: [Float]) -> [Float] {
        guard !logits.isEmpty else { return [] }
        switch self {
        case .greedy:
            var probabilities = [Float](repeating: 0, count: logits.count)
            probabilities[Self.argmax(logits)] = 1
            return probabilities
        case .configured(let configuration):
            var probabilities = SamplingPolicy.temperature(configuration.temperature)
                .distribution(from: logits)
            configuration.truncate(&probabilities)
            return probabilities
        case .temperature(let temperature):
            guard temperature > 0 else {
                return SamplingPolicy.greedy.distribution(from: logits)
            }
            // Shifted by the maximum before exponentiating. Not a nicety: a
            // 49152-entry logit row routinely holds values above 30, and
            // `exp(30)` is within a factor of 300 of overflowing fp32 — an
            // unshifted softmax produces infinities and then NaNs on real
            // models rather than on adversarial ones.
            var largest = -Float.infinity
            for value in logits where value > largest { largest = value }
            guard largest.isFinite else {
                return SamplingPolicy.greedy.distribution(from: logits)
            }
            var probabilities = [Float](repeating: 0, count: logits.count)
            var total: Float = 0
            for index in 0..<logits.count {
                let weight = expf((logits[index] - largest) / temperature)
                probabilities[index] = weight
                total += weight
            }
            guard total > 0 else {
                return SamplingPolicy.greedy.distribution(from: logits)
            }
            for index in 0..<probabilities.count { probabilities[index] /= total }
            return probabilities
        }
    }

    /// The token this policy chooses from `logits`.
    ///
    /// **Why this exists next to ``distribution(from:)`` rather than on top of
    /// it.** Greedy decoding does not need a distribution and building one is
    /// not free: at 49152 entries it allocates and zeroes 192 KiB, writes a
    /// single 1 into it, and then has ``draw(from:using:)`` walk the zeroes
    /// looking for it — three passes over the vocabulary and a large allocation,
    /// per token, to compute an argmax. Measured at 178 µs a token against a
    /// decode budget where the whole GPU costs 4.3 ms, which made the sampler
    /// the second largest host term in a decode step.
    ///
    /// Speculation still needs the distribution, and asks for it: the acceptance
    /// test compares the draft's probability of a token against the target's and
    /// neither is recoverable from a draw. This is the path for callers that
    /// only want the token.
    ///
    /// **One draw is taken from `generator` whatever the policy**, including
    /// greedy, which does not use it. That is deliberate and load-bearing:
    /// speculation's correctness argument is that the accepted prefix matches
    /// what the target alone would have produced *under the same policy and the
    /// same random stream*, and a greedy step that silently declined to advance
    /// the stream would put a speculative run and a plain one out of step at the
    /// first non-greedy draw after it.
    ///
    /// - Returns: an index into `logits`, or zero for an empty row.
    /// - Complexity: O(*vocabulary*), one pass for ``greedy`` and three
    ///   otherwise.
    public func token(
        from logits: [Float], using generator: inout some RandomNumberGenerator
    ) -> Int {
        guard !logits.isEmpty else { return 0 }
        switch self {
        case .greedy:
            _ = generator.next()
            return Self.argmax(logits)
        case .temperature, .configured:
            return Self.draw(from: distribution(from: logits), using: &generator)
        }
    }

    /// The index of the largest value, lowest index winning a tie.
    ///
    /// Public because it is what "the model's answer" means for anyone
    /// comparing two runs — a divergence study wants the token each run *would*
    /// have chosen, which is this and not a draw from a distribution.
    ///
    /// The tie rule is stated rather than left to the loop: two logits can be
    /// bit-identical, and a decoder whose answer then depended on iteration
    /// order would not be reproducible.
    ///
    /// **Four lanes, and the tie rule is what makes that safe.** Lane `j` sees
    /// indices `j, j+4, j+8, …` and keeps the earliest index attaining *its*
    /// maximum, because the update test is strictly greater. The global maximum
    /// is attained in at least one lane, every such lane reports its own
    /// earliest occurrence, and the reduction takes the smallest index among the
    /// lanes holding the largest value — which is the earliest occurrence
    /// overall. So the vectorised answer is the scalar one, index for index, and
    /// not merely "some maximum".
    ///
    /// A row of all-NaN has no maximum. `>` is false against NaN in every lane,
    /// so nothing updates and the answer is zero — the same answer the scalar
    /// loop gives, and stated here because it is a real row: a model that
    /// diverged produces one.
    ///
    /// - Complexity: O(*n*), one pass.
    public static func argmax(_ values: [Float]) -> Int {
        let count = values.count
        // A row longer than an `Int32` can index has no business in a sampler,
        // and the lane counters below are `Int32`. Answered by the plain loop
        // rather than by a trap.
        guard count > 4, count <= Int(Int32.max) else { return scalarArgmax(values) }

        var largest = SIMD4<Float>(repeating: -.infinity)
        // `Int32.max` marks "this lane never saw anything above -infinity", so a
        // row with no maximum reduces to no winner rather than to lane zero.
        var winner = SIMD4<Int32>(repeating: .max)
        var lanes = SIMD4<Int32>(0, 1, 2, 3)
        let vectorised = count & ~3
        values.withUnsafeBufferPointer { buffer in
            var index = 0
            while index < vectorised {
                let chunk = unsafe SIMD4<Float>(
                    buffer[index], buffer[index + 1], buffer[index + 2], buffer[index + 3])
                let better = chunk .> largest
                largest.replace(with: chunk, where: better)
                winner.replace(with: lanes, where: better)
                lanes &+= SIMD4<Int32>(repeating: 4)
                index += 4
            }
        }

        var best = -Float.infinity
        var at = Int32.max
        for lane in 0..<4
        where largest[lane] > best || (largest[lane] == best && winner[lane] < at) {
            best = largest[lane]
            at = winner[lane]
        }
        // The tail runs after every vectorised index, so the strict `>` keeps an
        // earlier winner exactly as the scalar loop would.
        var chosen = at == .max ? 0 : Int(at)
        var ceiling = at == .max ? -Float.infinity : best
        for tail in vectorised..<count where values[tail] > ceiling {
            ceiling = values[tail]
            chosen = tail
        }
        return chosen
    }

    /// The definition ``argmax(_:)`` is checked against, and its answer for a
    /// row too short or too long to vectorise.
    ///
    /// - Complexity: O(*n*).
    static func scalarArgmax(_ values: [Float]) -> Int {
        var best = 0
        var largest = -Float.infinity
        for index in 0..<values.count where values[index] > largest {
            largest = values[index]
            best = index
        }
        return best
    }
}

/// A reproducible random stream.
///
/// **Why not `SystemRandomNumberGenerator`.** Speculation is only provably
/// equivalent to plain decode when both draw from the same stream; a
/// non-reproducible generator makes the central claim of this file untestable.
/// A seeded generator turns "the distributions agree" into "the token sequences
/// are identical", which is a far stronger assertion and a far easier one to
/// debug.
///
/// SplitMix64: the standard finaliser, chosen because it is four lines, passes
/// the usual statistical batteries, and has no state beyond a counter — so two
/// generators seeded alike stay in step without any coordination.
public struct SeededGenerator: RandomNumberGenerator, Sendable {
    private var state: UInt64

    public init(seed: UInt64) {
        self.state = seed
    }

    public mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    /// A draw from `[0, 1)`.
    ///
    /// 53 bits, the most a `Double` represents exactly, so the value is uniform
    /// on the representable grid rather than merely close to uniform.
    public mutating func uniform() -> Double {
        Double(next() >> 11) * (1.0 / 9_007_199_254_740_992.0)
    }
}

extension SamplingPolicy {
    /// Draws one token from `probabilities`.
    ///
    /// Inverse transform over the cumulative sum. O(*vocabulary*) rather than
    /// the O(log *n*) an alias table would give, which is the right trade here:
    /// building the table is O(*n*) too, and it would be rebuilt every token
    /// because the distribution changes every token.
    ///
    /// - Returns: an index into `probabilities`. Rounding in the cumulative sum
    ///   can leave the draw fractionally above the total, so the last entry with
    ///   any mass is returned rather than an index off the end.
    /// - Complexity: O(*vocabulary*).
    public static func draw(
        from probabilities: [Float], using generator: inout some RandomNumberGenerator
    ) -> Int {
        let threshold = Double(generator.next() >> 11) * (1.0 / 9_007_199_254_740_992.0)
        var cumulative = 0.0
        var last = 0
        for index in 0..<probabilities.count where probabilities[index] > 0 {
            cumulative += Double(probabilities[index])
            last = index
            if threshold < cumulative { return index }
        }
        return last
    }
}
