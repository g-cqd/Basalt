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

    /// `probabilities` must sum to 1 on entry and is left summing to 1; top-k reuses top-p's sort rather than a selection algorithm since they're within a constant of each other at 49152 entries.
    func truncate(_ probabilities: inout [Float]) {
        guard topK != nil || topP != nil || minP != nil, probabilities.count > 1 else { return }
        // Ties break by the lower identifier — plain `>` would make the order unstable and results non-reproducible.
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
        if let minP, minP > 0 {
            let floor = minP * probabilities[ordered[0]]
            var reached = keep
            for rank in 0 ..< keep where probabilities[ordered[rank]] < floor {
                reached = rank
                break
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
