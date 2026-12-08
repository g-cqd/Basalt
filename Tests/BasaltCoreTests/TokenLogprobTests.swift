import Foundation
import Testing

@testable import BasaltCore

/// The arithmetic of a reported log-probability: a log-softmax, and the likeliest alternatives in order.
@Suite("Token log-probabilities")
struct TokenLogprobTests {
    @Test func `a token's log-probability is its log-softmax, and the alternatives come likeliest first`() {
        let logits: [Float] = [1, 4, 2, -.infinity, 3]
        let normaliser = Float(log([1.0, 4, 2, 3].map { exp($0) }.reduce(0, +)))
        let reported = TokenLogprob.of(2, in: logits, top: 3)
        #expect(abs(reported.logprob - (2 - normaliser)) < 1e-5)
        #expect(reported.top.map(\.token) == [1, 4, 2])
        #expect(abs(reported.top[0].logprob - (4 - normaliser)) < 1e-5)
        let total = (0 ..< logits.count).map { exp(Double(TokenLogprob.of($0, in: logits, top: 0).logprob)) }
        #expect(abs(total.reduce(0, +) - 1) < 1e-5)
    }

    @Test func `no alternatives when none are asked, and never more than the vocabulary`() {
        #expect(TokenLogprob.of(0, in: [1, 2], top: 0).top.isEmpty)
        #expect(TokenLogprob.of(0, in: [1, 2], top: 5).top.map(\.token) == [1, 0])
        #expect(TokenLogprob.of(7, in: [1, 2], top: 1).logprob == -.infinity)
    }
}
