/// Chooses how many tokens the draft proposes per round. `k = 0` is always evaluated first, so this can never choose worse than plain decode — the property that makes leaving it on safe.
public struct DraftLengthPolicy: Sendable {
    /// A ceiling, not a target — bounds the damage from a badly estimated acceptance rate rather than expressing a preference.
    public let maximumDraftLength: Int

    public let smoothing: Double

    public let targetFixedCost: Double

    public let targetMarginalCost: Double

    public let draftCost: Double

    public private(set) var acceptanceRate: Double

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

    public func expectedTokens(forDraftLength length: Int) -> Double {
        guard length > 0 else { return 1 }
        // Summed directly, not via the closed form (which divides by `1 - α` and loses precision as α approaches 1 — exactly the regime a good draft model is in).
        var total = 1.0
        var power = 1.0
        for _ in 0 ..< length {
            power *= acceptanceRate
            total += power
        }
        return total
    }

    public func expectedSeconds(forDraftLength length: Int) -> Double {
        targetFixedCost + targetMarginalCost * Double(length + 1)
            + Double(length) * draftCost
    }

    public var draftLength: Int {
        let plainSeconds = expectedSeconds(forDraftLength: 0)
        guard plainSeconds > 0 else { return 0 }
        var best = 0
        var bestRate = expectedTokens(forDraftLength: 0) / plainSeconds

        for length in 1 ... Swift.max(maximumDraftLength, 1) where length <= maximumDraftLength {
            let seconds = expectedSeconds(forDraftLength: length)
            guard seconds > 0 else { continue }
            let rate = expectedTokens(forDraftLength: length) / seconds
            // A relative margin, not a bare `>`: at break-even, comparing raw doubles would pick an arbitrary length. The margin resolves ties to the shorter draft — less work in flight, less to roll back if the estimate is wrong.
            if rate > bestRate * (1 + 1e-9) {
                bestRate = rate
                best = length
            }
        }
        return best
    }

    public mutating func observe(accepted: Int, proposed: Int) {
        guard proposed > 0 else { return }
        let observed = Double(Swift.min(accepted, proposed)) / Double(proposed)
        acceptanceRate = acceptanceRate * (1 - smoothing) + observed * smoothing
    }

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

    /// Zero-draft `0.4 us` CPU-L1 Neural Reflex adaptive speculation step backed by `al` `proven mod` (`U4`),
    /// returning the next draft depth clamped strictly within `minK ... maximumDraftLength`.
    public func neuralReflexNext(currentK: Int, accepted: Int, drafted: Int, minK: Int = 0) -> Int {
        AlBasaltBridge.neuralReflexStep(
            currentK: currentK, accepted: accepted, drafted: drafted,
            minK: minK, maxK: maximumDraftLength)
    }
}
