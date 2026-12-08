import Foundation

/// One generated token's log-probability under the model, and the likeliest tokens at that step: what an API's
/// `logprobs` reports. Read from the model's logits before any bias, penalty, temperature or schema mask, so it is the
/// model's own distribution, whatever the sampler then did with it.
public struct TokenLogprob: Sendable, Equatable {
    public struct Candidate: Sendable, Equatable {
        public let token: Int
        public let logprob: Float

        public init(token: Int, logprob: Float) {
            self.token = token
            self.logprob = logprob
        }
    }

    public let token: Int
    /// Natural log.
    public let logprob: Float
    /// The `count` likeliest tokens, likeliest first.
    public let top: [Candidate]

    public init(token: Int, logprob: Float, top: [Candidate]) {
        self.token = token
        self.logprob = logprob
        self.top = top
    }

    /// `token`'s log-softmax in `logits`, and the `count` likeliest tokens. One pass for the normaliser, one for the
    /// candidates, kept in a sorted array no longer than `count`.
    public static func of(_ token: Int, in logits: [Float], top count: Int) -> TokenLogprob {
        guard !logits.isEmpty else { return TokenLogprob(token: token, logprob: -.infinity, top: []) }
        var largest = -Float.infinity
        for value in logits where value > largest { largest = value }
        var sum: Double = 0
        for value in logits where value > -.infinity { sum += Double(Foundation.exp(value - largest)) }
        let normaliser = largest + Float(Foundation.log(sum))
        var best: [Candidate] = []
        let wanted = Swift.max(0, Swift.min(count, logits.count))
        if wanted > 0 {
            best.reserveCapacity(wanted + 1)
            for (index, value) in logits.enumerated() where best.count < wanted || value > best[best.count - 1].logprob
            {
                let at = best.firstIndex { $0.logprob < value } ?? best.count
                best.insert(Candidate(token: index, logprob: value), at: at)
                if best.count > wanted { best.removeLast() }
            }
        }
        let chosen = token >= 0 && token < logits.count ? logits[token] - normaliser : -.infinity
        return TokenLogprob(
            token: token, logprob: chosen,
            top: best.map { Candidate(token: $0.token, logprob: $0.logprob - normaliser) })
    }
}
