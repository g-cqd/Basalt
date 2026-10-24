/// A fixed adjustment added to chosen tokens' logits before anything else sees them: `-infinity` bans a token, a positive value
/// favours it. Applied before the repetition penalties and the policy, so a ban holds under greedy choice and every truncation.
/// If the bans leave no token at all the generation throws ``EngineError/noTokenAllowed`` rather than answer with a banned one.
public struct LogitBias: Sendable, Hashable {
    /// Token identifier to the amount added to its logit.
    public var biases: [Int: Float]

    public init(_ biases: [Int: Float] = [:]) {
        self.biases = biases
    }

    public static let none = LogitBias()

    public var isActive: Bool { !biases.isEmpty }

    /// A token outside the row is ignored, not an error: a bias list written for one vocabulary stays harmless against another.
    ///
    /// - Complexity: O(*biases*).
    public func apply(to logits: inout [Float]) {
        for (token, bias) in biases where token >= 0 && token < logits.count {
            logits[token] += bias
        }
    }
}
