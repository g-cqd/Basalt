/// Chooses how many tokens the draft proposes per round.
///
/// **Why this is not a constant.** The gain from speculation is
/// `E[accepted] / time`, and both terms move with *k*: proposing more tokens
/// raises the expected haul but the extra proposals are the least likely to be
/// accepted, while the cost rises linearly and without any such discount. A
/// fixed *k* is therefore right at exactly one acceptance rate and wrong
/// everywhere else — and the acceptance rate is a property of the *text*, not of
/// the model pair. A list of names is drafted almost perfectly; an argument's
/// first clause is not.
///
/// **Why it is not a heuristic ladder either.** The usual "accepted everything,
/// add one; rejected early, subtract one" has no notion of what a draft costs,
/// so it cannot express the one answer that matters most — that at a bad enough
/// ratio the right *k* is **zero** and speculation should stop. This policy
/// derives *k* from a cost model whose two inputs are measured, so "do not
/// speculate" is simply what the arithmetic returns when drafting does not pay.
///
/// ### The model
/// With a per-token acceptance rate `α`, drafting `k` tokens and verifying them
/// in one pass yields
///
/// ```
/// E[accepted] = 1 + α + α² + … + αᵏ = (1 - α^(k+1)) / (1 - α)
/// ```
///
/// tokens — the `1` is the bonus token the verification pass produces for free
/// even when the very first proposal is rejected, which is why speculation never
/// yields *fewer* tokens per round than plain decode. The round costs
///
/// ```
/// time(k) = targetFixedCost + targetMarginalCost·(k + 1) + k·draftCost
/// ```
///
/// and *k* is chosen to maximise the ratio. At `k = 0` the ratio is exactly
/// plain decode, so the policy can never choose something worse than not
/// speculating at all — which is the property that makes it safe to leave on.
///
/// ### The marginal term is the one that decides everything
/// `targetMarginalCost` is what one *extra* verified position adds to a target
/// pass. On a bandwidth-bound backend it is nearly zero — the weights are read
/// once whatever `k` is, which is the entire physical basis of speculation — and
/// the policy will choose large `k`. On a compute-bound backend it is a large
/// fraction of a whole step and the policy will choose small `k` or none. Both
/// are correct answers to different machines, which is why the number is
/// measured rather than assumed.
public struct DraftLengthPolicy: Sendable {
    /// The most tokens that may be proposed in one round.
    ///
    /// A ceiling rather than a target. Beyond a handful the expected haul is
    /// flat — `α^k` has already collapsed — while the cost is still linear, so
    /// this exists to bound the damage from a badly estimated `α` rather than to
    /// express a preference.
    public let maximumDraftLength: Int

    /// How quickly the acceptance estimate follows the text.
    ///
    /// The rate genuinely varies within one generation, so the estimate has to
    /// be a moving one; too fast and it chases noise from single rounds, too
    /// slow and it spends a paragraph adapting. Weighting the newest round at
    /// 0.2 gives a memory of roughly five rounds, which is a few dozen tokens.
    public let smoothing: Double

    /// Seconds a target pass costs before any position is verified.
    public let targetFixedCost: Double

    /// Seconds each verified position adds to a target pass.
    public let targetMarginalCost: Double

    /// Seconds one draft step costs.
    public let draftCost: Double

    /// The running estimate of the per-token acceptance rate.
    public private(set) var acceptanceRate: Double

    /// - Parameters:
    ///   - acceptanceRate: what to assume before anything has been observed.
    ///     0.6 is a deliberately mid-range guess; the first round replaces most
    ///     of it.
    /// - Precondition: the costs are non-negative and `maximumDraftLength` is
    ///   at least zero.
    public init(
        maximumDraftLength: Int = 8,
        smoothing: Double = 0.2,
        targetFixedCost: Double,
        targetMarginalCost: Double,
        draftCost: Double,
        acceptanceRate: Double = 0.6
    ) {
        self.maximumDraftLength = Swift.max(maximumDraftLength, 0)
        self.smoothing = Swift.min(Swift.max(smoothing, 0), 1)
        self.targetFixedCost = Swift.max(targetFixedCost, 0)
        self.targetMarginalCost = Swift.max(targetMarginalCost, 0)
        self.draftCost = Swift.max(draftCost, 0)
        self.acceptanceRate = Swift.min(Swift.max(acceptanceRate, 0), 1)
    }

    /// Expected tokens emitted by a round that proposes `length`.
    ///
    /// - Complexity: O(1).
    public func expectedTokens(forDraftLength length: Int) -> Double {
        guard length > 0 else { return 1 }
        // Summed directly rather than through the closed form, which divides by
        // `1 - α` and loses all its significant digits as the rate approaches
        // one — the regime a good draft model is actually in.
        var total = 1.0
        var power = 1.0
        for _ in 0..<length {
            power *= acceptanceRate
            total += power
        }
        return total
    }

    /// Seconds a round that proposes `length` is expected to take.
    ///
    /// - Complexity: O(1).
    public func expectedSeconds(forDraftLength length: Int) -> Double {
        targetFixedCost + targetMarginalCost * Double(length + 1)
            + Double(length) * draftCost
    }

    /// The draft length that maximises expected tokens per second.
    ///
    /// - Returns: `0` when no positive length beats plain decode, which is the
    ///   answer whenever the draft is not enough cheaper than the target or the
    ///   text is not being drafted well. Speculation turning itself off is a
    ///   result, not a failure.
    /// - Complexity: O(``maximumDraftLength``).
    public var draftLength: Int {
        // Plain decode is the incumbent and is evaluated first, so every later
        // candidate has to unseat it rather than merely tie with it.
        let plainSeconds = expectedSeconds(forDraftLength: 0)
        guard plainSeconds > 0 else { return 0 }
        var best = 0
        var bestRate = expectedTokens(forDraftLength: 0) / plainSeconds

        for length in 1...Swift.max(maximumDraftLength, 1) where length <= maximumDraftLength {
            let seconds = expectedSeconds(forDraftLength: length)
            guard seconds > 0 else { continue }
            let rate = expectedTokens(forDraftLength: length) / seconds
            // A *relative* margin, not a bare `>`. At break-even — a draft
            // costing exactly one target step against a perfect acceptance rate
            // — the predicted throughput is algebraically identical at every
            // length, and comparing raw doubles then picks whichever length
            // happens to round up. The margin makes the tie resolve to the
            // shorter draft, which is the right answer: equal predicted
            // throughput at a shorter length is less work in flight and less to
            // roll back when the estimate turns out wrong.
            if rate > bestRate * (1 + 1e-9) {
                bestRate = rate
                best = length
            }
        }
        return best
    }

    /// Folds one round's outcome into the acceptance estimate.
    ///
    /// - Parameters:
    ///   - accepted: proposals the target kept, `0 ... proposed`.
    ///   - proposed: proposals the draft made this round.
    /// - Complexity: O(1).
    public mutating func observe(accepted: Int, proposed: Int) {
        guard proposed > 0 else { return }
        let observed = Double(Swift.min(accepted, proposed)) / Double(proposed)
        acceptanceRate = acceptanceRate * (1 - smoothing) + observed * smoothing
    }

    /// The same policy with its costs replaced by measured ones.
    ///
    /// Used once the generation has timed enough rounds to know what its own
    /// forwards actually cost, so the first estimate does not have to be right.
    /// - Complexity: O(1).
    public func measuring(
        targetFixedCost: Double, targetMarginalCost: Double, draftCost: Double
    ) -> DraftLengthPolicy {
        var updated = DraftLengthPolicy(
            maximumDraftLength: maximumDraftLength,
            smoothing: smoothing,
            targetFixedCost: targetFixedCost,
            targetMarginalCost: targetMarginalCost,
            draftCost: draftCost,
            acceptanceRate: acceptanceRate)
        updated.acceptanceRate = acceptanceRate
        return updated
    }
}
