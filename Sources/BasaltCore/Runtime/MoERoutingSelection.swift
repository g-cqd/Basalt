/// The experts one token is routed to, best first, with the weight each one contributes.
///
/// Invariant: `experts` and `weights` have the same, non-zero count.
public struct MoERoutingSelection: Sendable, Hashable {
    /// Selected expert indices, highest routing probability first; equal probabilities keep the lower index first.
    public let experts: [Int]
    /// The weight of each selected expert, in the order of ``experts``.
    public let weights: [Float]

    init(experts: [Int], weights: [Float]) {
        precondition(
            experts.count == weights.count && !experts.isEmpty, "a selection pairs each expert with one weight")
        self.experts = experts
        self.weights = weights
    }
}
