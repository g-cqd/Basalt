/// What the target model decided about one proposed token.
public enum SpeculativeVerdict: Sendable, Hashable {
    /// The proposal stands. The token is exactly what the target would have
    /// produced, and the draft's key/value entry for it is valid.
    case accepted

    /// The proposal is discarded and this token takes its place.
    ///
    /// The replacement is drawn from the *residual* distribution rather than
    /// from the target's, which is the entire subtlety of the algorithm: the
    /// rejection already carries information about which tokens the draft
    /// over-proposed, and sampling from the target directly would double-count
    /// it and skew the output.
    case rejected(replacement: Int)
}

/// The modified rejection sampling that makes speculation exact.
///
/// **The claim.** Let `q` be the draft's distribution, `p` the target's, and let
/// the proposal `x` be drawn from `q`. Accept `x` with probability
/// `min(1, p[x] / q[x])`; otherwise draw a replacement from the normalised
/// residual `max(0, p - q)`. Then the emitted token is distributed **exactly**
/// as `p` — not approximately, and not in the limit. The draft model influences
/// how *fast* tokens arrive and has no influence whatever on *which* tokens
/// arrive.
///
/// **Why it is true**, in the two lines the test checks numerically:
///
/// ```
/// P(emit y) = q[y]·min(1, p[y]/q[y])                     ← accepted
///           + (1 - Σₓ min(q[x], p[x]))·max(0, p[y]-q[y]) / Σᵢ max(0, p[i]-q[i])
/// ```
///
/// The first term is `min(q[y], p[y])`. In the second, `Σᵢ max(0, p[i]-q[i])`
/// equals `1 - Σᵢ min(p[i], q[i])` because both distributions sum to one, so the
/// leading factor and the denominator cancel exactly and what is left is
/// `max(0, p[y] - q[y])`. The two terms sum to `p[y]`.
///
/// That cancellation is the whole algorithm, and it is why the residual may not
/// be replaced by `p` "for simplicity": doing so leaves the first term intact
/// and makes the second `(1 - Σ min)·p[y]`, which is not `p[y]` unless the two
/// models already agree.
///
/// - Parameters:
///   - proposed: the token the draft drew from `draft`. The theorem assumes it
///     was drawn from that distribution; feeding a token chosen some other way
///     does not make the result wrong, it makes it undefined.
///   - draft: `q`, the proposer's probabilities.
///   - target: `p`, the verifier's probabilities. Must be the same length.
///   - generator: the stream the acceptance coin and any replacement come from.
/// - Returns: ``SpeculativeVerdict/accepted``, or a replacement token.
/// - Complexity: O(*vocabulary*) on rejection, O(1) on acceptance. The
///   asymmetry is the right way round — acceptance is the common case and the
///   one speculation exists to make cheap.
public func verifySpeculativeProposal(
    _ proposed: Int,
    draft: [Float],
    target: [Float],
    using generator: inout some RandomNumberGenerator
) -> SpeculativeVerdict {
    guard proposed >= 0, proposed < target.count, draft.count == target.count else {
        // A proposal outside the vocabulary cannot be what the target would
        // have said, so it is rejected in favour of the target's own choice.
        // Reached only if a draft and a target disagree about the vocabulary,
        // which is a configuration error rather than a sampling event.
        return .rejected(replacement: SamplingPolicy.argmax(target))
    }
    let proposalUnderDraft = Double(draft[proposed])
    let proposalUnderTarget = Double(target[proposed])
    // `q[x]` is positive for any token actually drawn from `q`. The branch is
    // for a caller that proposed some other way, and for the rounding case where
    // a cumulative sum walked past a zero-probability entry: then the ratio is
    // whatever the target thinks, which keeps the emission inside the target's
    // support instead of admitting a token it gives no mass to.
    let acceptanceProbability: Double =
        proposalUnderDraft > 0
        ? Swift.min(1, proposalUnderTarget / proposalUnderDraft)
        : (proposalUnderTarget > 0 ? 1 : 0)

    let coin = Double(generator.next() >> 11) * (1.0 / 9_007_199_254_740_992.0)
    if coin < acceptanceProbability { return .accepted }

    return .rejected(
        replacement: SamplingPolicy.draw(
            from: residualDistribution(draft: draft, target: target), using: &generator))
}

/// The normalised positive part of `target - draft`.
///
/// The distribution a rejection draws from. Exposed at module scope rather than
/// hidden inside the verifier so that the exactness proof can evaluate the
/// identity above term by term instead of only observing its consequences.
///
/// - Returns: probabilities summing to 1. When the positive part has no mass —
///   which, both inputs being distributions, happens only when they are equal —
///   the target's own distribution is returned. That case is unreachable through
///   a rejection, because two identical distributions accept with certainty;
///   returning `target` rather than a zero vector keeps the function total.
/// - Complexity: O(*vocabulary*).
public func residualDistribution(draft: [Float], target: [Float]) -> [Float] {
    var residual = [Float](repeating: 0, count: target.count)
    var total: Double = 0
    for index in 0..<target.count {
        let excess = Double(target[index]) - Double(index < draft.count ? draft[index] : 0)
        if excess > 0 {
            residual[index] = Float(excess)
            total += excess
        }
    }
    guard total > 0 else { return target }
    for index in 0..<residual.count {
        residual[index] = Float(Double(residual[index]) / total)
    }
    return residual
}
