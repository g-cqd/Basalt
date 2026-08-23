/// The three ways a caller can push a decoder away from what it has already
/// said.
///
/// **Why these live outside ``SamplingPolicy``.** A policy is a function of one
/// logit row. A penalty is a function of the row *and of the history*, which
/// means it cannot be a case of the same enum without every distribution query
/// growing a history parameter — including the ones speculation makes, where
/// asking for "the distribution at position *j*" has to mean the same thing for
/// the draft and for the target or the acceptance ratio is comparing two
/// different things. So penalties are a transform applied to the logits *before*
/// a policy sees them, and a speculative decoder that wants them applies the same
/// transform to both models.
///
/// ### The three are not variations of each other
/// - ``repetition`` is multiplicative and scale-free: it divides a positive
///   logit and multiplies a negative one, so the penalty is proportional to how
///   strongly the model wanted the token. It is the CTRL formulation, and it is
///   what `llama.cpp` means by `repeat_penalty`.
/// - ``frequency`` is subtractive and grows with the number of times the token
///   appeared, so a token said five times is pushed five times as hard.
/// - ``presence`` is subtractive and flat: said once or said five times, the
///   same push. It is what discourages *revisiting* a topic rather than
///   *repeating* a word.
///
/// The last two are OpenAI's, and are additive in the logit domain, so they
/// compose: a caller may set all three.
public struct RepetitionPenalties: Sendable, Hashable {
    /// Divides positive logits and multiplies negative ones. `1` is off.
    ///
    /// - Precondition: positive. A value below 1 *rewards* repetition, which is
    ///   a legitimate thing to want and is not guarded against.
    public var repetition: Float

    /// Subtracted once per prior occurrence. `0` is off.
    public var frequency: Float

    /// Subtracted once if the token occurred at all. `0` is off.
    public var presence: Float

    /// How many of the most recent tokens count as history.
    ///
    /// Bounded rather than unbounded because an unbounded window makes a long
    /// conversation progressively unable to say ordinary words: after two
    /// thousand tokens almost the whole vocabulary has been used, and a penalty
    /// applied to almost everything is a penalty applied to nothing except the
    /// few tokens that have not appeared yet — which are the rare ones.
    public var window: Int

    public init(
        repetition: Float = 1, frequency: Float = 0, presence: Float = 0, window: Int = 64
    ) {
        self.repetition = repetition
        self.frequency = frequency
        self.presence = presence
        self.window = window
    }

    /// Nothing penalised.
    public static let none = RepetitionPenalties()

    /// Whether this would change any logit.
    public var isActive: Bool {
        (repetition != 1 || frequency != 0 || presence != 0) && window > 0
    }

    /// Pushes down the logits of tokens in the recent history.
    ///
    /// The prompt counts as history, and deliberately so: a model asked to
    /// summarise a passage will otherwise repeat it back, and the penalty a
    /// caller set to prevent that would only start applying to what the model
    /// itself had said.
    ///
    /// - Parameters:
    ///   - logits: one score per vocabulary entry, modified in place.
    ///   - history: every token seen, oldest first. Only the last ``window`` of
    ///     them are read.
    /// - Complexity: O(min(*history*, *window*)). Independent of the vocabulary,
    ///   which is what lets this run every token at 128k entries.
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
                // Sign-aware, and it has to be: dividing a negative logit by 1.1
                // would move it *up*, rewarding exactly the token being
                // penalised. This is the single most common way a repetition
                // penalty is implemented backwards.
                value = value > 0 ? value / repetition : value * repetition
            }
            value -= frequency * Float(count)
            value -= presence
            logits[token] = value
        }
    }
}
