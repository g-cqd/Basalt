/// The truncations and the temperature a caller wants applied to a logit row.
///
/// **Why these five and not a `[String: Float]`.** Every one of them changes
/// which tokens are *reachable*, not merely how likely they are, and a sampler
/// whose knobs were a dictionary could not state its own order of application —
/// which is the thing that actually decides what comes out.
///
/// ### The order is part of the contract
/// Stated here because engines disagree and the disagreement is invisible until
/// two of them produce different text from the same seed and the same numbers:
///
/// 1. **Temperature**, on the logits.
/// 2. **Top-k**, keeping the `k` most likely.
/// 3. **Top-p**, keeping the shortest prefix of the sorted distribution whose
///    mass reaches `p`.
/// 4. **Min-p**, keeping everything within a factor of the most likely token.
/// 5. **Renormalise.**
///
/// That is `transformers`' order. `llama.cpp` truncates *first* and applies
/// temperature last, which gives a different surviving set whenever the
/// temperature is not 1 — top-p over a flattened distribution keeps more tokens
/// than top-p over a sharp one. Neither is wrong; this engine picks the one where
/// `topP` means "the top 90% of the distribution I asked to sample from", and
/// says so rather than letting a reader assume.
///
/// Each truncation always keeps at least one token, so no combination of these
/// can produce an empty distribution and no caller can accidentally make
/// generation impossible.
public struct SamplingConfiguration: Sendable, Hashable {
    /// Divides the logits. `0` means ``SamplingPolicy/greedy`` — spelled as a
    /// value rather than as a division by zero.
    public var temperature: Float

    /// Keep only the `k` most likely tokens. `nil` keeps all of them.
    ///
    /// Ties are broken by the lower identifier, so a vocabulary with duplicate
    /// logits still gives the same set on every run.
    public var topK: Int?

    /// Keep the shortest prefix of the sorted distribution whose mass reaches
    /// this. `nil` keeps all of it. Nucleus sampling.
    public var topP: Float?

    /// Keep tokens at least this fraction as likely as the most likely one.
    /// `nil` keeps all of them.
    ///
    /// Unlike top-p this adapts to how confident the model is: where the model
    /// is certain it keeps almost nothing, and where it is unsure it keeps a
    /// wide field. Which is why it composes usefully with a high temperature and
    /// top-p does not.
    public var minP: Float?

    public init(
        temperature: Float = 1, topK: Int? = nil, topP: Float? = nil, minP: Float? = nil
    ) {
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.minP = minP
    }

    /// Nothing truncated, nothing warmed — a plain draw from the model's own
    /// distribution.
    public static let unrestricted = SamplingConfiguration()

    /// Applies the truncations to a distribution, in the documented order.
    ///
    /// - Parameter probabilities: a distribution summing to 1. Modified in
    ///   place and left summing to 1.
    /// - Complexity: O(*vocabulary* log *vocabulary*) when top-p is set, from
    ///   the sort it needs; O(*vocabulary*) otherwise. Top-k uses the same sort
    ///   rather than a selection algorithm, because the two are within a
    ///   constant of each other at 49152 entries and the sorted order is what
    ///   top-p needs anyway.
    func truncate(_ probabilities: inout [Float]) {
        guard topK != nil || topP != nil || minP != nil, probabilities.count > 1 else { return }
        // Descending by probability, ties by the lower identifier. The tie rule
        // is what makes a truncation reproducible across runs and machines.
        let ordered = probabilities.indices.sorted {
            probabilities[$0] == probabilities[$1]
                ? $0 < $1 : probabilities[$0] > probabilities[$1]
        }

        var keep = ordered.count
        if let topK, topK > 0 { keep = Swift.min(keep, topK) }
        if let topP, topP > 0, topP < 1 {
            var cumulative: Float = 0
            var reached = keep
            for rank in 0..<keep {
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
            for rank in 0..<keep where probabilities[ordered[rank]] < floor {
                reached = rank
                break
            }
            keep = Swift.min(keep, reached)
        }
        keep = Swift.max(keep, 1)
        guard keep < ordered.count else { return }

        var total: Float = 0
        for rank in 0..<keep { total += probabilities[ordered[rank]] }
        for rank in keep..<ordered.count { probabilities[ordered[rank]] = 0 }
        guard total > 0 else {
            // Every surviving token had zero mass, which can only happen if the
            // whole row did. Fall back to the single most likely rather than
            // dividing by zero.
            probabilities[ordered[0]] = 1
            return
        }
        for rank in 0..<keep { probabilities[ordered[rank]] /= total }
    }
}
