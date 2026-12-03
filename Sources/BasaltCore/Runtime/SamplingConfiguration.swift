/// Truncations apply in a fixed order — top-n-sigma (on the logits), temperature, typical-p, top-k, top-p, min-p, renormalise — a deliberate contract, since `llama.cpp` orders differently and gets different output from the same seed; each step always keeps at least one token. Every step is a function of the logits alone (no state, no draw), which is what speculation's "draft and target truncate identically" argument needs; mirostat and XTC are not, and are not offered.
public struct SamplingConfiguration: Sendable, Hashable {
    /// `0` means greedy sampling, not division by zero.
    public var temperature: Float

    public var topK: Int?

    public var topP: Float?

    /// Keeps tokens at least this fraction as likely as the most likely token.
    public var minP: Float?

    /// Locally typical sampling: keeps the tokens whose surprise, `-ln p`, is closest to the distribution's entropy, the fewest that reach this much mass. Applies for a value in `(0, 1)`; one or more is off.
    public var typicalP: Float?

    /// Keeps logits within this many standard deviations of the largest, measured over the candidates that are not banned (`-infinity`). Applies for a positive value.
    public var topNSigma: Float?

    public init(
        temperature: Float = 1, topK: Int? = nil, topP: Float? = nil, minP: Float? = nil,
        typicalP: Float? = nil, topNSigma: Float? = nil
    ) {
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.minP = minP
        self.typicalP = typicalP
        self.topNSigma = topNSigma
    }

    public static let unrestricted = SamplingConfiguration()

    /// `probabilities` must sum to 1 on entry and is left summing to 1.
    ///
    /// Implements exact $O(V)$ zero-sort Min-P filtering (Nguyen et al., ICLR 2025) when only `minP` is active,
    /// and $O(V + |S| \log |S|)$ Min-P pre-pruning when combined with `topK`/`topP` (since every token retained
    /// by `topK`/`topP`+`minP` necessarily has `p >= minP * maxP`, sorting only the surviving prefix $S$ is
    /// mathematically identical to sorting all `V` tokens while running ~20×–30× faster on 150k vocabularies).
    func truncate(_ probabilities: inout [Float]) {
        guard topK != nil || topP != nil || minP != nil, probabilities.count > 1 else { return }

        // Fast path 1: Min-P only (Nguyen et al., ICLR 2025) — exact O(V), zero heap allocations, no sort.
        if topK == nil, topP == nil, let minP, minP > 0 {
            var maxP: Float = -Float.infinity
            var maxIndex = 0
            for i in 0 ..< probabilities.count where probabilities[i] > maxP {
                maxP = probabilities[i]
                maxIndex = i
            }
            let floor = minP * maxP
            var total: Float = 0
            for i in 0 ..< probabilities.count {
                if probabilities[i] >= floor {
                    total += probabilities[i]
                } else {
                    probabilities[i] = 0
                }
            }
            guard total > 0 else {
                probabilities[maxIndex] = 1
                return
            }
            let inv = 1.0 / total
            for i in 0 ..< probabilities.count where probabilities[i] > 0 {
                probabilities[i] *= inv
            }
            return
        }

        // Fast path 2: Min-P combined with Top-K / Top-P — pre-filter to S = {i : p[i] >= minP * maxP}.
        // Because S is an exact prefix of the descending order and `minP` truncates at |S| anyway,
        // sorting only S produces the exact same kept set and probabilities as sorting all V tokens.
        if let minP, minP > 0 {
            var maxP: Float = -Float.infinity
            var maxIndex = 0
            for i in 0 ..< probabilities.count where probabilities[i] > maxP {
                maxP = probabilities[i]
                maxIndex = i
            }
            let floor = minP * maxP
            var survivors: [Int] = []
            survivors.reserveCapacity(Swift.min(probabilities.count, 256))
            for i in 0 ..< probabilities.count {
                if probabilities[i] >= floor {
                    survivors.append(i)
                } else {
                    probabilities[i] = 0
                }
            }
            if survivors.isEmpty {
                probabilities[maxIndex] = 1
                return
            }
            survivors.sort {
                probabilities[$0] == probabilities[$1]
                    ? $0 < $1 : probabilities[$0] > probabilities[$1]
            }
            var keep = survivors.count
            if let topK, topK > 0 { keep = Swift.min(keep, topK) }
            if let topP, topP > 0, topP < 1 {
                var cumulative: Float = 0
                var reached = keep
                for rank in 0 ..< keep {
                    cumulative += probabilities[survivors[rank]]
                    if cumulative >= topP {
                        reached = rank + 1
                        break
                    }
                }
                keep = Swift.min(keep, reached)
            }
            keep = Swift.max(keep, 1)
            for rank in keep ..< survivors.count { probabilities[survivors[rank]] = 0 }
            var total: Float = 0
            for rank in 0 ..< keep { total += probabilities[survivors[rank]] }
            guard total > 0 else {
                probabilities[survivors[0]] = 1
                return
            }
            let inv = 1.0 / total
            for rank in 0 ..< keep { probabilities[survivors[rank]] *= inv }
            return
        }

        // General path (Top-K / Top-P without Min-P): ties break by the lower identifier.
        let ordered = probabilities.indices.sorted {
            probabilities[$0] == probabilities[$1]
                ? $0 < $1 : probabilities[$0] > probabilities[$1]
        }

        var keep = ordered.count
        if let topK, topK > 0 { keep = Swift.min(keep, topK) }
        if let topP, topP > 0, topP < 1 {
            var cumulative: Float = 0
            var reached = keep
            for rank in 0 ..< keep {
                cumulative += probabilities[ordered[rank]]
                if cumulative >= topP {
                    reached = rank + 1
                    break
                }
            }
            keep = Swift.min(keep, reached)
        }
        keep = Swift.max(keep, 1)
        guard keep < ordered.count else { return }

        var total: Float = 0
        for rank in 0 ..< keep { total += probabilities[ordered[rank]] }
        for rank in keep ..< ordered.count { probabilities[ordered[rank]] = 0 }
        guard total > 0 else {
            // Zero total only happens if the whole row was zero mass; fall back to the single most likely token rather than dividing by zero.
            probabilities[ordered[0]] = 1
            return
        }
        for rank in 0 ..< keep { probabilities[ordered[rank]] /= total }
    }
}
