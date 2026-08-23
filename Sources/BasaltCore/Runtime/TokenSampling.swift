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
    /// - Complexity: O(*n*).
    public static func argmax(_ values: [Float]) -> Int {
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
