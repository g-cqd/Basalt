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
    func truncate(_ probabilities: inout [Float]) {
        guard topK != nil || topP != nil || minP != nil, probabilities.count > 1 else { return }
        if topK == nil, topP == nil, let minP, minP > 0 {
            Self.truncateMinPOnly(&probabilities, minP: minP)
            return
        }
        var candidates: [Int]
        if let minP, minP > 0 {
            let (survivors, maxIndex) = Self.filterMinP(&probabilities, minP: minP)
            if survivors.isEmpty {
                probabilities[maxIndex] = 1
                return
            }
            candidates = survivors
        } else {
            candidates = Array(probabilities.indices)
        }
        candidates.sort {
            probabilities[$0] == probabilities[$1] ? $0 < $1 : probabilities[$0] > probabilities[$1]
        }
        let keep = retainedCount(in: candidates, probabilities: probabilities)
        Self.normaliseRetained(&probabilities, ordered: candidates, keep: keep)
    }

    private static func truncateMinPOnly(_ probabilities: inout [Float], minP: Float) {
        let (maxP, maxIndex) = peakProbability(probabilities)
        let floor = minP * maxP
        var total: Float = 0
        for i in 0 ..< probabilities.count {
            if probabilities[i] >= floor { total += probabilities[i] } else { probabilities[i] = 0 }
        }
        guard total > 0 else {
            probabilities[maxIndex] = 1
            return
        }
        let inv = 1.0 / total
        for i in 0 ..< probabilities.count where probabilities[i] > 0 { probabilities[i] *= inv }
    }

    private static func filterMinP(_ probabilities: inout [Float], minP: Float) -> ([Int], Int) {
        let (maxP, maxIndex) = peakProbability(probabilities)
        let floor = minP * maxP
        var survivors: [Int] = []
        survivors.reserveCapacity(Swift.min(probabilities.count, 256))
        for i in 0 ..< probabilities.count {
            if probabilities[i] >= floor { survivors.append(i) } else { probabilities[i] = 0 }
        }
        return (survivors, maxIndex)
    }

    private static func peakProbability(_ probabilities: [Float]) -> (Float, Int) {
        var maxP: Float = -Float.infinity
        var maxIndex = 0
        for i in 0 ..< probabilities.count where probabilities[i] > maxP {
            maxP = probabilities[i]
            maxIndex = i
        }
        return (maxP, maxIndex)
    }

    private func retainedCount(in ordered: [Int], probabilities: [Float]) -> Int {
        var keep = ordered.count
        if let topK, topK > 0 { keep = Swift.min(keep, topK) }
        if let topP, topP > 0, topP < 1 {
            var cumulative: Float = 0
            for rank in 0 ..< keep {
                cumulative += probabilities[ordered[rank]]
                if cumulative >= topP {
                    keep = rank + 1
                    break
                }
            }
        }
        return Swift.max(keep, 1)
    }

    private static func normaliseRetained(
        _ probabilities: inout [Float], ordered: [Int], keep: Int
    ) {
        for rank in keep ..< ordered.count { probabilities[ordered[rank]] = 0 }
        var total: Float = 0
        for rank in 0 ..< keep { total += probabilities[ordered[rank]] }
        guard total > 0 else {
            probabilities[ordered[0]] = 1
            return
        }
        let inv = 1.0 / total
        for rank in 0 ..< keep { probabilities[ordered[rank]] *= inv }
    }
}
