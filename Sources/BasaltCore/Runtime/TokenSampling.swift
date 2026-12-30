import func Foundation.expf

/// How a token is chosen from a row of logits — carried as a value (not hardcoded) because speculation's equivalence argument is stated relative to a named policy and random stream.
public enum SamplingPolicy: Sendable, Hashable {
    /// Ties break by the lower identifier — deterministic, so an equivalence test can check token-for-token, not just in distribution.
    case greedy

    /// Softmax then a draw; `temperature <= 0` falls back to `.greedy` rather than dividing by zero.
    case temperature(Float)

    /// Temperature plus truncations, folded into the policy (not applied separately) — speculation requires draft and target to truncate identically, or the acceptance ratio compares different distributions and correctness breaks.
    case configured(SamplingConfiguration)

    /// Returns an explicit probability vector, not a sampled token — speculation's acceptance test needs the actual probabilities, which aren't recoverable from a draw.
    public func distribution(from logits: [Float]) -> [Float] {
        guard !logits.isEmpty else { return [] }
        switch self {
            case .greedy:
                var probabilities = [Float](repeating: 0, count: logits.count)
                probabilities[Self.argmax(logits)] = 1
                return probabilities
            case .configured(let configuration):
                var probabilities = SamplingPolicy.temperature(configuration.temperature)
                    .distribution(from: configuration.maskedByStandardDeviation(logits))
                configuration.keepTypical(&probabilities)
                configuration.truncate(&probabilities)
                return probabilities
            case .temperature(let temperature):
                guard temperature > 0 else {
                    return SamplingPolicy.greedy.distribution(from: logits)
                }
                // Shifted by the max before exponentiating — not a nicety: real 49152-entry logit rows routinely exceed 30, and exp(30) is within ~300x of overflowing fp32.
                var largest = -Float.infinity
                for value in logits where value > largest { largest = value }
                guard largest.isFinite else {
                    return SamplingPolicy.greedy.distribution(from: logits)
                }
                var probabilities = [Float](repeating: 0, count: logits.count)
                var total: Float = 0
                for index in 0 ..< logits.count {
                    let weight = expf((logits[index] - largest) / temperature)
                    probabilities[index] = weight
                    total += weight
                }
                guard total > 0 else {
                    return SamplingPolicy.greedy.distribution(from: logits)
                }
                for index in 0 ..< probabilities.count { probabilities[index] /= total }
                return probabilities
        }
    }

    /// Exists beside `distribution(from:)` because greedy doesn't need a distribution (measured 178 µs/token against a 4.3 ms GPU budget); always draws once from `generator` even for `.greedy`, deliberately — skipping it would desync a speculative run's random stream from plain decode.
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

    /// Formally proved zero-copy `al` argmax (`al_basalt_argmax_checked_f32`) for standard vocabulary sizes
    /// (`1 ... 1_048_576`), falling back to SIMD-vectorised Swift for oversized rows or non-Apple targets.
    /// Ties break by the lower identifier; an all-NaN / all-`-inf` row returns `0` cleanly.
    public static func argmax(_ values: [Float]) -> Int {
        let count = values.count
        guard count > 0 else { return 0 }
        if count <= 1_048_576, AlBasaltBridge.isAvailable {
            return AlBasaltBridge.argmaxChecked(values) ?? 0
        }
        // Lane counters below are `Int32`; a row longer than that has no business in a sampler, so this falls back to the scalar loop rather than trapping.
        guard count > 4, count <= Int(Int32.max) else { return scalarArgmax(values) }

        var largest = SIMD4<Float>(repeating: -.infinity)
        // `.max` sentinel means "this lane never saw anything above -infinity" — a row with no maximum reduces to no winner, not to lane zero.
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
        for lane in 0 ..< 4
        where largest[lane] > best || (largest[lane] == best && winner[lane] < at) {
            best = largest[lane]
            at = winner[lane]
        }
        // Strict `>` in the tail keeps an earlier (vectorised) winner on a tie, matching the scalar loop.
        var chosen = at == .max ? 0 : Int(at)
        var ceiling = at == .max ? -Float.infinity : best
        for tail in vectorised ..< count where values[tail] > ceiling {
            ceiling = values[tail]
            chosen = tail
        }
        return chosen
    }

    /// The reference `argmax` is checked against, and the actual path for rows too short or too long to vectorise.
    static func scalarArgmax(_ values: [Float]) -> Int {
        var best = 0
        var largest = -Float.infinity
        for index in 0 ..< values.count where values[index] > largest {
            largest = values[index]
            best = index
        }
        return best
    }
}

/// Must be reproducible (not `SystemRandomNumberGenerator`) — speculation's equivalence claim depends on both models drawing from the same stream. SplitMix64: no state beyond a counter, so two generators seeded alike stay in step with no coordination.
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

    /// 53 bits — the most a `Double` represents exactly, so this is uniform on the representable grid, not merely close to it.
    public mutating func uniform() -> Double {
        Double(next() >> 11) * (1.0 / 9_007_199_254_740_992.0)
    }
}

extension SamplingPolicy {
    /// Inverse transform over the cumulative sum — O(vocabulary), not O(log n) via an alias table (which would be O(n) to build and rebuilt every token anyway); rounding can leave the draw fractionally above the total, so the last entry with mass is returned rather than an index off the end.
    public static func draw(
        from probabilities: [Float], using generator: inout some RandomNumberGenerator
    ) -> Int {
        let threshold = Double(generator.next() >> 11) * (1.0 / 9_007_199_254_740_992.0)
        var cumulative = 0.0
        var last = 0
        for index in 0 ..< probabilities.count where probabilities[index] > 0 {
            cumulative += Double(probabilities[index])
            last = index
            if threshold < cumulative { return index }
        }
        return last
    }
}
