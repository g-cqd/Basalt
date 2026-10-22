public enum SpeculativeVerdict: Sendable, Hashable {
    /// Exactly what the target would have produced — the draft's key/value entry for it is already valid, no recompute needed.
    case accepted

    /// Drawn from the *residual* distribution, not the target's directly — sampling from `target` on rejection would double-count what the draft over-proposed and skew the output.
    case rejected(replacement: Int)
}

/// Exact: the emitted token is distributed exactly as `target`, not approximately — but only if `proposed` was actually drawn from `draft`'s distribution (otherwise undefined).
public func verifySpeculativeProposal(
    _ proposed: Int,
    draft: [Float],
    target: [Float],
    using generator: inout some RandomNumberGenerator
) -> SpeculativeVerdict {
    guard proposed >= 0, proposed < target.count, draft.count == target.count else {
        return .rejected(replacement: SamplingPolicy.argmax(target))
    }
    let proposalUnderDraft = Double(draft[proposed])
    let proposalUnderTarget = Double(target[proposed])
    // Handles `q[x] == 0` (a caller-supplied proposal, or fp rounding past a zero-probability entry) — falls back to whatever the target thinks, keeping the emission inside the target's support.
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

/// The normalised positive part of `target - draft`; when they're exactly equal (no positive part), returns `target` unchanged rather than a zero vector, keeping the function total — unreachable via an actual rejection, since identical distributions always accept.
public func residualDistribution(draft: [Float], target: [Float]) -> [Float] {
    var residual = [Float](repeating: 0, count: target.count)
    var total: Double = 0
    for index in 0 ..< target.count {
        let excess = Double(target[index]) - Double(index < draft.count ? draft[index] : 0)
        if excess > 0 {
            residual[index] = Float(excess)
            total += excess
        }
    }
    guard total > 0 else { return target }
    for index in 0 ..< residual.count {
        residual[index] = Float(Double(residual[index]) / total)
    }
    return residual
}
