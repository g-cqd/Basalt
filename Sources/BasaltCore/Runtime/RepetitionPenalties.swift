/// Three ways to push a decoder away from its own history: `repetition` is multiplicative (scale-free), `frequency`/`presence` are additive in the logit domain — all three compose.
public struct RepetitionPenalties: Sendable, Hashable {
    /// Divides positive logits and multiplies negative ones. `1` is off; a value below 1 rewards repetition (legitimate, not guarded against).
    public var repetition: Float

    public var frequency: Float

    public var presence: Float

    public var window: Int

    public init(
        repetition: Float = 1, frequency: Float = 0, presence: Float = 0, window: Int = 64
    ) {
        self.repetition = repetition
        self.frequency = frequency
        self.presence = presence
        self.window = window
    }

    public static let none = RepetitionPenalties()

    public var isActive: Bool {
        (repetition != 1 || frequency != 0 || presence != 0) && window > 0
    }

    /// Pushes down logits of tokens in recent history — the prompt counts too, deliberately, so a summarisation task's penalty doesn't only kick in once the model starts repeating itself.
    public func apply(to logits: inout [Float], history: some BidirectionalCollection<Int>) {
        guard isActive, !logits.isEmpty else { return }
        var counts: [Int: Int] = [:]
        counts.reserveCapacity(Swift.min(window, history.count))
        for token in history.suffix(window) where token >= 0 && token < logits.count {
            counts[token, default: 0] += 1
        }
        for (token, count) in counts {
            var value = logits[token]
            if repetition != 1 {
                // Sign-aware: dividing a negative logit by 1.1 would move it up, rewarding the token being penalised — the most common way this is implemented backwards.
                value = value > 0 ? value / repetition : value * repetition
            }
            value -= frequency * Float(count)
            value -= presence
            logits[token] = value
        }
    }
}
