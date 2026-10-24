/// A fixed adjustment to chosen tokens' logits: a finite amount is added, `-infinity` bans the token, a positive value favours it.
/// A ban is a mask, not arithmetic: ``apply(to:)`` assigns `-infinity` (so a model logit that is already infinite cannot turn it into
/// NaN), and ``enforceBans(on:)`` assigns it again after anything that came later, because a repetition penalty below one multiplies
/// `-infinity` by a negative number and revives the token. A generation applies the bias first and enforces the bans last, before the
/// constraint's mask; if that leaves no token to choose it throws ``EngineError/noTokenAllowed`` rather than answer with a banned one.
public struct LogitBias: Sendable, Hashable {
    /// Token identifier to the amount added to its logit; `-infinity` is a ban, and a value that is not a number is ignored.
    public var biases: [Int: Float]

    public init(_ biases: [Int: Float] = [:]) {
        self.biases = biases
    }

    public static let none = LogitBias()

    public var isActive: Bool { !biases.isEmpty }

    /// Whether any token is banned, that is whether ``enforceBans(on:)`` has anything to do.
    public var hasBans: Bool { biases.values.contains(-.infinity) }

    /// Adds each finite bias and assigns each ban. A token outside the row is ignored, not an error: a bias list written for one
    /// vocabulary stays harmless against another.
    ///
    /// - Complexity: O(*biases*).
    public func apply(to logits: inout [Float]) {
        for (token, bias) in biases where token >= 0 && token < logits.count && !bias.isNaN {
            if bias == -.infinity {
                logits[token] = -.infinity
            } else {
                logits[token] += bias
            }
        }
    }

    /// Bans again every token this bias bans: the last word, after the penalties and DRY have had theirs.
    ///
    /// - Complexity: O(*biases*).
    public func enforceBans(on logits: inout [Float]) {
        for (token, bias) in biases where bias == -.infinity && token >= 0 && token < logits.count {
            logits[token] = -.infinity
        }
    }

    /// Whether a row leaves a token to choose. The scan ends at the first logit that does, so on a normal row it reads one value.
    ///
    /// - Parameters:
    ///   - logits: The row after the bias, penalties, DRY and any mask.
    ///   - strict: True when a ban or a mask could have emptied the row. A NaN is then not a candidate either: the argmax of a row
    ///     with no maximum is token 0, which may be exactly the token that was banned. Without a ban or a mask the row is the
    ///     model's own and keeps its documented NaN behaviour (the sampler answers token 0).
    /// - Returns: `true` if some logit is a candidate.
    /// - Complexity: O(*logits*) in the worst case, O(1) on a row whose first logit is a candidate.
    static func leavesAChoice(in logits: [Float], strict: Bool) -> Bool {
        strict ? logits.contains { !$0.isNaN && $0 != -.infinity } : logits.contains { $0 != -.infinity }
    }
}
