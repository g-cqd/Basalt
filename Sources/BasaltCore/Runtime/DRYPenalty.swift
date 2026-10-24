import func Foundation.logf
import func Foundation.powf

/// "Don't repeat yourself": penalises a token that would extend a sequence already present in the recent history, the longer the
/// repeat the harder, so a model can reuse a word or a phrase but not loop a passage. Where a repetition penalty sees single tokens,
/// this sees runs.
///
/// A token that would extend a repeat of length `L` (in tokens already in the history) has `multiplier * base^(L - allowedLength)`
/// subtracted from its logit, when `L >= allowedLength`. A sequence breaker (a token or a short token sequence, such as a newline)
/// ends a repeat: matches do not reach back past the most recent one, and a single-token breaker is never itself penalised.
///
/// Breakers are token-identifier sequences. Turning a breaker string into every token sequence that can spell it (llama.cpp's
/// "overlapping" enumeration) needs the tokenizer and is the caller's job; a tail longer than 20 tokens is truncated, as there.
public struct DRYPenalty: Sendable, Hashable {
    /// `0` is off.
    public var multiplier: Float

    /// Growth per extra repeated token; below `1` is off.
    public var base: Float

    /// The longest repeat that is free. Below zero is read as zero, whenever it is set (a repeat cannot be shorter than nothing, and
    /// llama.cpp's own `int` arithmetic on a negative value is undefined at the extreme): this property is public and mutable, so the
    /// clamp is applied each time the penalty is, not once at construction. At zero every token that already follows another in the
    /// history is penalised by `multiplier`, as in llama.cpp.
    public var allowedLength: Int

    /// How many of the most recent tokens to look at; `nil` is all of them, zero or less is off.
    public var window: Int?

    public var sequenceBreakers: [[Int]]

    public init(
        multiplier: Float, base: Float = 1.75, allowedLength: Int = 2, window: Int? = nil,
        sequenceBreakers: [[Int]] = []
    ) {
        self.multiplier = multiplier
        self.base = base
        self.allowedLength = allowedLength
        self.window = window
        self.sequenceBreakers = sequenceBreakers
    }

    public static let none = DRYPenalty(multiplier: 0)

    /// Off for a zero multiplier, a base below one, a window of zero or less, and for a multiplier or base that is not a finite number
    /// (a NaN would turn every logit into NaN, an infinity into a ban the bias mask is meant to own).
    public var isActive: Bool {
        multiplier != 0 && multiplier.isFinite && base >= 1 && base.isFinite && (window ?? 1) > 0
    }

    /// The tail of a breaker, past its head token, is limited to this many tokens.
    private static let maximumTail = 20

    /// The longest exponent whose power still fits a `Float`.
    private static let floatMaximumLog: Float = 88.7228391

    /// Subtracts the penalties from `logits`. Tokens outside the row are ignored.
    ///
    /// - Complexity: the repeat lengths come from one linear Z-algorithm pass, O(*window*). Finding where a breaker limits them is not
    ///   linear: for each position it compares every breaker that starts with that token, each tail up to 20 tokens, so the worst case
    ///   (breakers that all share the tokens the context is made of) is O(*window* · *breakers* · 20); with no breakers it is O(*window*).
    public func apply(to logits: inout [Float], history: some BidirectionalCollection<Int>) {
        guard isActive, !logits.isEmpty else { return }
        let allowedLength = Swift.max(self.allowedLength, 0)
        let context = Array(history.suffix(window ?? history.count))
        let count = context.count
        guard count > allowedLength else { return }
        let heads = breakerTails()

        let limit = repeatLimit(of: context, heads: heads)
        guard limit >= allowedLength else { return }

        // Z-algorithm over the reversed context: `repeats[count - 1 - k]` is how long the last tokens also appear ending `k` tokens
        // back, clamped to `limit` so that a repeat does not cross a breaker.
        var repeats = [Int](repeating: 0, count: count)
        let last = count - 1
        var left = 0
        var right = 0
        for k in 1 ..< count {
            if k > right {
                var length = 0
                while length + k < count, context[last - length] == context[last - (length + k)] { length += 1 }
                repeats[last - k] = Swift.min(length, limit)
                if length > 0 {
                    left = k
                    right = k + length - 1
                }
            } else {
                let mirrored = k - left
                let rightPart = right - k + 1
                if repeats[last - mirrored] < rightPart {
                    repeats[last - k] = Swift.min(repeats[last - mirrored], limit)
                } else {
                    var end = right + 1
                    while end < count, context[last - end] == context[last - (end - k)] { end += 1 }
                    repeats[last - k] = Swift.min(end - k, limit)
                    left = k
                    right = end - 1
                }
            }
        }

        // The token after a repeated suffix is the one that would extend it; keep the longest repeat per token.
        var longest: [Int: Int] = [:]
        // A repeat of length zero counts when the free length is zero: llama.cpp records the token with no repeat and penalises it by
        // `multiplier`, so "no entry yet" and "an entry of zero" must stay different here.
        for position in 0 ..< count - 1 where repeats[position] >= allowedLength {
            let next = context[position + 1]
            if (longest[next] ?? -1) < repeats[position] { longest[next] = repeats[position] }
        }

        var ceiling = 0
        if base > 1.000001 { ceiling = Int(Self.floatMaximumLog / logf(base)) }
        for (token, length) in longest where token >= 0 && token < logits.count {
            if heads[token]?.contains(where: \.isEmpty) == true { continue }
            var exponent = length - allowedLength
            if ceiling > 0, exponent > ceiling { exponent = ceiling }
            logits[token] -= multiplier * powf(base, Float(exponent))
        }
    }

    /// Each breaker's head token mapped to the tails that follow it (empty for a single-token breaker).
    private func breakerTails() -> [Int: [[Int]]] {
        var heads: [Int: [[Int]]] = [:]
        for breaker in sequenceBreakers {
            guard let head = breaker.first else { continue }
            heads[head, default: []].append(Array(breaker.dropFirst().prefix(Self.maximumTail)))
        }
        return heads
    }

    /// How many tokens back a repeat may reach: stops at the most recent breaker, with whatever of its tail precedes it.
    private func repeatLimit(of context: [Int], heads: [Int: [[Int]]]) -> Int {
        let count = context.count
        guard !heads.isEmpty else { return count }
        for distance in 0 ..< count {
            guard let tails = heads[context[count - 1 - distance]] else { continue }
            var longest = -1
            for tail in tails where tail.count > longest && tail.count <= distance {
                let matches = tail.indices.allSatisfy { context[count - 1 - (distance - $0 - 1)] == tail[$0] }
                if matches { longest = tail.count }
            }
            if longest >= 0 { return distance - longest }
        }
        return count
    }
}
