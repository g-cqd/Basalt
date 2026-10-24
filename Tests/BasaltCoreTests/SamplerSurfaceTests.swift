import Foundation
import Testing

@testable import BasaltCore

/// The samplers that fill the gap to llama.cpp's set and fit this engine's contract: a policy is a pure function from logits to a
/// distribution (speculation compares draft and target distributions), so typical-p and top-n-sigma are policy knobs, a logit bias
/// is a per-generation adjustment, and DRY is a history penalty beside the repetition penalties. Mirostat and XTC are absent by
/// design: one is stateful and the other draws, so neither is a function of the logits alone.
///
/// Expected values are worked out by hand or by a deliberately naive reference written from each definition, never by calling the
/// implementation under test.
@Suite("Sampler surface")
struct SamplerSurfaceTests {
    private func support(_ probabilities: [Float]) -> Set<Int> {
        Set(probabilities.indices.filter { probabilities[$0] > 0 })
    }

    // MARK: - Typical sampling

    /// p = [1/2, 1/4, 1/8, 1/8]: entropy 1.2130 nats; the shifted scores |-ln p - H| are 0.520, 0.173, 0.866 and 0.866, so the
    /// order of typicality is the quarter, the half, then the two eighths.
    private let typicalLogits: [Float] = [0.5, 0.25, 0.125, 0.125].map { logf($0) }

    @Test func `typical-p keeps the most typical tokens, not the most likely`() {
        let policy = SamplingPolicy.configured(SamplingConfiguration(typicalP: 0.2))
        #expect(support(policy.distribution(from: typicalLogits)) == [1])
        let wider = SamplingPolicy.configured(SamplingConfiguration(typicalP: 0.7))
        let distribution = wider.distribution(from: typicalLogits)
        #expect(support(distribution) == [0, 1])
        #expect(abs(distribution.reduce(0, +) - 1) < 1e-5)
        // The survivors keep their relative odds.
        #expect(abs(distribution[0] / distribution[1] - 2) < 1e-4)
    }

    @Test func `typical-p of one or more, and unset, leave the distribution alone`() {
        let plain = SamplingPolicy.temperature(1).distribution(from: typicalLogits)
        for typical in [Float?.none, 1.0, 2.0] {
            let sut = SamplingPolicy.configured(SamplingConfiguration(typicalP: typical))
                .distribution(from: typicalLogits)
            #expect(sut == plain)
        }
    }

    @Test func `typical-p never empties the distribution`() {
        let sut = SamplingPolicy.configured(SamplingConfiguration(typicalP: 0.000_001))
            .distribution(from: typicalLogits)
        #expect(support(sut).count == 1)
        #expect(abs(sut.reduce(0, +) - 1) < 1e-5)
    }

    // MARK: - Top-n-sigma

    /// Logits 4 down to -3: mean 0.5, standard deviation sqrt(42 / 8) = 2.2913. n = 1 keeps logits at or above 4 - 2.2913 = 1.709
    /// (4, 3 and 2); n = 2 keeps those at or above -0.583 (down to 0).
    private let ladder: [Float] = [4, 3, 2, 1, 0, -1, -2, -3]

    /// n = 1.3 separates the population deviation from the sample one: the threshold is 4 - 1.3 * 2.2913 = 1.021 against
    /// 4 - 1.3 * 2.4495 = 0.816, and the logit 1 falls between them (kept only under the sample deviation).
    @Test(arguments: [(Float(1), Set([0, 1, 2])), (Float(1.3), Set([0, 1, 2])), (Float(2), Set([0, 1, 2, 3, 4]))])
    func `top-n-sigma keeps the logits within n standard deviations of the largest`(n: Float, expected: Set<Int>) {
        let sut = SamplingPolicy.configured(SamplingConfiguration(topNSigma: n)).distribution(from: ladder)
        #expect(support(sut) == expected)
        #expect(abs(sut.reduce(0, +) - 1) < 1e-5)
    }

    @Test func `top-n-sigma off and at zero is a no-op, and a wide n keeps everything`() {
        let plain = SamplingPolicy.temperature(1).distribution(from: ladder)
        for sigma in [Float?.none, 0, 100] {
            #expect(
                SamplingPolicy.configured(SamplingConfiguration(topNSigma: sigma)).distribution(from: ladder) == plain)
        }
    }

    @Test func `top-n-sigma ignores a banned token when it measures the spread`() {
        // A -infinity logit is not a candidate: it must not drag the mean down or inflate the deviation.
        let banned = ladder + [-.infinity]
        let sut = SamplingPolicy.configured(SamplingConfiguration(topNSigma: 1)).distribution(from: banned)
        #expect(support(sut) == [0, 1, 2])
    }

    @Test func `typical-p and top-n-sigma compose with the existing truncations`() {
        let sut = SamplingPolicy.configured(SamplingConfiguration(topK: 2, topNSigma: 2)).distribution(from: ladder)
        #expect(support(sut) == [0, 1])
        #expect(abs(sut.reduce(0, +) - 1) < 1e-5)
    }

    // MARK: - Logit bias

    @Test func `a bias adds to the logit it names and to no other`() {
        var logits: [Float] = [1, 2, 3]
        LogitBias([0: 0.5, 2: -1]).apply(to: &logits)
        #expect(logits == [1.5, 2, 2])
    }

    @Test func `a negative infinity bias bans a token under greedy choice`() {
        var logits: [Float] = [1, 5, 3]
        #expect(SamplingPolicy.argmax(logits) == 1)
        LogitBias([1: -.infinity]).apply(to: &logits)
        #expect(SamplingPolicy.argmax(logits) == 2)
        #expect(SamplingPolicy.temperature(1).distribution(from: logits)[1] == 0)
    }

    @Test func `a token outside the row is ignored, not a crash`() {
        var logits: [Float] = [1, 2]
        LogitBias([-1: 9, 2: 9, 99: 9]).apply(to: &logits)
        #expect(logits == [1, 2])
    }

    @Test func `no bias is inactive and a bias is active`() {
        #expect(!LogitBias.none.isActive)
        #expect(!LogitBias([:]).isActive)
        #expect(LogitBias([3: 1]).isActive)
    }

    // MARK: - DRY

    /// The worked example in llama.cpp's own comments: a b c c b c y a b c, with a = 0, b = 1, c = 2, y = 3. The last three tokens
    /// (a b c) appeared before, ending at the first c, so another c would extend a repeat of length 3; the "c" after "b" (b c) is
    /// a repeat of length 2 that a y would extend.
    @Test func `DRY penalises the tokens that would extend a repeated sequence`() {
        let history = [0, 1, 2, 2, 1, 2, 3, 0, 1, 2]
        var logits = [Float](repeating: 0, count: 5)
        DRYPenalty(multiplier: 0.8, base: 2, allowedLength: 2).apply(to: &logits, history: history)
        // c extends a length-3 repeat: 0.8 * 2^(3 - 2); y a length-2 repeat: 0.8 * 2^(2 - 2). Nothing else is touched.
        #expect(logits == [0, 0, -1.6, -0.8, 0])
    }

    @Test func `DRY is off at a zero multiplier, a short context, or a zero window`() {
        let history = [0, 1, 2, 2, 1, 2, 3, 0, 1, 2]
        for penalty in [
            DRYPenalty(multiplier: 0), DRYPenalty(multiplier: 1, window: 0),
            DRYPenalty(multiplier: 1, allowedLength: 20)
        ] {
            var logits = [Float](repeating: 0, count: 5)
            penalty.apply(to: &logits, history: history)
            #expect(logits == [Float](repeating: 0, count: 5))
        }
        var short = [Float](repeating: 0, count: 5)
        DRYPenalty(multiplier: 1).apply(to: &short, history: [0, 1])
        #expect(short == [Float](repeating: 0, count: 5))
        #expect(!DRYPenalty.none.isActive)
        #expect(DRYPenalty(multiplier: 0.5).isActive)
    }

    @Test func `a sequence breaker stops a repeat from reaching back past it`() {
        // 4 9 0 1 | 4 9 0 1: the last four tokens repeat the first four, so a 4 would extend a repeat of length 4 (penalty
        // 2^(4 - 2) = 4). The breaker 9 sits two tokens from the end, so no repeat may be longer than 2 (penalty 2^0 = 1).
        let history = [4, 9, 0, 1, 4, 9, 0, 1]
        var open = [Float](repeating: 0, count: 10)
        DRYPenalty(multiplier: 1, base: 2, allowedLength: 2).apply(to: &open, history: history)
        #expect(open[4] == -4)
        var broken = [Float](repeating: 0, count: 10)
        DRYPenalty(multiplier: 1, base: 2, allowedLength: 2, sequenceBreakers: [[9]])
            .apply(to: &broken, history: history)
        #expect(broken[4] == -1)
        // A single-token breaker is a boundary, never a token to push away.
        #expect(broken[9] == 0)
    }

    @Test func `the window bounds how far back DRY looks`() {
        let history = [0, 1, 2, 7, 7, 7, 7, 0, 1]
        var wide = [Float](repeating: 0, count: 8)
        DRYPenalty(multiplier: 1, base: 2, allowedLength: 2).apply(to: &wide, history: history)
        #expect(wide[2] != 0)
        var narrow = [Float](repeating: 0, count: 8)
        DRYPenalty(multiplier: 1, base: 2, allowedLength: 2, window: 4).apply(to: &narrow, history: history)
        #expect(narrow[2] == 0)
    }

    @Test func `a huge repeat does not overflow the penalty`() {
        let history = [Int](repeating: 3, count: 400)
        var logits = [Float](repeating: 0, count: 5)
        DRYPenalty(multiplier: 1, base: 1.75, allowedLength: 2).apply(to: &logits, history: history)
        #expect(logits[3].isFinite)
        #expect(logits[3] < 0)
    }

    /// A reference written from the definition, quadratic and sharing nothing with the implementation's linear-time search.
    private func reference(_ penalty: DRYPenalty, history: [Int], width: Int) -> [Float] {
        var logits = [Float](repeating: 0, count: width)
        guard penalty.multiplier != 0, penalty.base >= 1, penalty.window != 0 else { return logits }
        let context = Array(history.suffix(penalty.window ?? .max))
        let n = context.count
        guard n > penalty.allowedLength else { return logits }
        var limit = n
        scan: for distance in 0 ..< n {
            var longest = -1
            for breaker in penalty.sequenceBreakers where breaker.first == context[n - 1 - distance] {
                let tail = Array(breaker.dropFirst())
                guard tail.count > longest, tail.count <= distance else { continue }
                if tail.indices.allSatisfy({ context[n - 1 - (distance - $0 - 1)] == tail[$0] }) {
                    longest = tail.count
                }
            }
            if longest >= 0 {
                limit = distance - longest
                break scan
            }
        }
        guard limit >= penalty.allowedLength else { return logits }
        var longestAfter: [Int: Int] = [:]
        for end in 0 ..< n - 1 {
            var length = 0
            while length <= end, length < limit, context[end - length] == context[n - 1 - length] { length += 1 }
            if length >= penalty.allowedLength {
                longestAfter[context[end + 1]] = max(longestAfter[context[end + 1]] ?? 0, length)
            }
        }
        let ceiling = penalty.base > 1.000001 ? Int(88.7228391 / Double(logf(penalty.base))) : 0
        for (token, length) in longestAfter where token < width {
            if penalty.sequenceBreakers.contains(where: { $0 == [token] }) { continue }
            var exponent = length - penalty.allowedLength
            if ceiling > 0, exponent > ceiling { exponent = ceiling }
            logits[token] -= penalty.multiplier * powf(penalty.base, Float(exponent))
        }
        return logits
    }

    @Test(arguments: 0 ..< 60)
    func `DRY equals the quadratic reference on repetitive random contexts`(seed: Int) {
        var generator = SeededGenerator(seed: UInt64(seed) &+ 1)
        // Few distinct tokens so that repeats are common, which is where the linear-time search can go wrong.
        let alphabet = 2 + seed % 4
        let history = (0 ..< 20 + seed % 40).map { _ in Int(generator.next() % UInt64(alphabet)) }
        let breakers: [[[Int]]] = [[], [[0]], [[1, 0]], [[0], [2, 1]]]
        let penalty = DRYPenalty(
            multiplier: 0.5 + Float(seed % 3), base: 1.5 + Float(seed % 2) * 0.25, allowedLength: seed % 4,
            window: seed % 5 == 0 ? 12 : nil, sequenceBreakers: breakers[seed % breakers.count])
        var logits = [Float](repeating: 0, count: alphabet + 1)
        penalty.apply(to: &logits, history: history)
        let expected = reference(penalty, history: history, width: alphabet + 1)
        for token in logits.indices {
            #expect(abs(logits[token] - expected[token]) < 1e-4, "token \(token), seed \(seed)")
        }
    }

    // MARK: - Invalid configuration, which the public mutable properties can hold

    @Test(arguments: [Int.min, -1_000_000, -1])
    func `a negative allowed length is read as zero, at construction and after mutation`(length: Int) {
        let history = [1, 1, 1]
        var zero = [Float](repeating: 0, count: 2)
        DRYPenalty(multiplier: 1, base: 2, allowedLength: 0).apply(to: &zero, history: history)
        var built = [Float](repeating: 0, count: 2)
        DRYPenalty(multiplier: 1, base: 2, allowedLength: length).apply(to: &built, history: history)
        #expect(built == zero)
        var penalty = DRYPenalty(multiplier: 1, base: 2, allowedLength: 2)
        penalty.allowedLength = length
        var mutated = [Float](repeating: 0, count: 2)
        penalty.apply(to: &mutated, history: history)
        #expect(mutated == zero)
        #expect(zero[1] < 0)
    }

    @Test func `an allowed length past the history, or the largest Int, penalises nothing and does not overflow`() {
        for length in [10, Int.max] {
            var row = [Float](repeating: 0, count: 2)
            DRYPenalty(multiplier: 1, allowedLength: length).apply(to: &row, history: [1, 1, 1])
            #expect(row == [0, 0])
        }
    }

    @Test func `a multiplier or base that is not a finite number leaves the row alone`() {
        for penalty in [
            DRYPenalty(multiplier: .nan), DRYPenalty(multiplier: .infinity), DRYPenalty(multiplier: -.infinity),
            DRYPenalty(multiplier: 1, base: .nan), DRYPenalty(multiplier: 1, base: .infinity)
        ] {
            #expect(!penalty.isActive)
            var row: [Float] = [0, 0, 0]
            penalty.apply(to: &row, history: [1, 1, 1, 1])
            #expect(row == [0, 0, 0])
        }
    }

    /// With nothing free, a token that follows another in the history is penalised even though no repeat precedes it, as llama.cpp
    /// does (checked against its own code in `DRYLlamaOracleTests`): history 0 1 2 gives tokens 1 and 2 `multiplier * base^0`.
    @Test func `at an allowed length of zero every token that follows another is penalised by the multiplier`() {
        var row = [Float](repeating: 0, count: 3)
        DRYPenalty(multiplier: 1, base: 2, allowedLength: 0).apply(to: &row, history: [0, 1, 2])
        #expect(row == [0, -1, -1])
    }

    // MARK: - A ban is a mask, not arithmetic on infinity

    /// Found in review: logits [0, 0], a ban on token 0, then a repetition penalty of -1 over a history containing token 0 gave
    /// [+infinity, 0]: `-infinity * -1` is `+infinity`, so greedy choice picked the banned token. The documentation permits a
    /// repetition penalty below one, so a ban cannot rely on infinities surviving the arithmetic that follows it.
    @Test func `a ban survives a negative repetition penalty applied after it`() {
        var logits: [Float] = [0, 0]
        let bias = LogitBias([0: -.infinity])
        bias.apply(to: &logits)
        RepetitionPenalties(repetition: -1).apply(to: &logits, history: [0])
        #expect(logits[0] == .infinity, "the premise: the penalty alone revives the token")
        bias.enforceBans(on: &logits)
        #expect(logits[0] == -.infinity)
        #expect(SamplingPolicy.argmax(logits) == 1)
    }

    @Test func `a ban is not undone, or turned into NaN, by a logit that is already infinite`() {
        var logits: [Float] = [.infinity, 0, .nan]
        let bias = LogitBias([0: -.infinity, 2: -.infinity])
        bias.apply(to: &logits)
        #expect(logits == [-.infinity, 0, -.infinity])
        // +infinity plus -infinity is NaN; assigning the ban is what keeps it a ban.
        #expect(!logits.contains { $0.isNaN })
    }

    @Test func `a finite bias is added and a bias that is not a number is ignored`() {
        var logits: [Float] = [1, 2, 3]
        LogitBias([0: 0.5, 1: .nan, 2: .infinity]).apply(to: &logits)
        #expect(logits[0] == 1.5)
        #expect(logits[1] == 2)
        #expect(logits[2] == .infinity)
    }

    @Test func `no ban means no bans to enforce, and the row is left alone`() {
        var logits: [Float] = [.infinity, 1]
        let bias = LogitBias([1: 4])
        #expect(!bias.hasBans)
        bias.enforceBans(on: &logits)
        #expect(logits == [.infinity, 1])
        #expect(LogitBias([3: -.infinity]).hasBans)
    }

    /// With a ban or a mask in play, a NaN is not a token to choose: the argmax of a row with no maximum is token 0, which may be
    /// exactly the banned one. Without either, the row is the model's own and keeps its documented NaN behaviour.
    private static let choiceCases: [(row: [Float], strict: Bool, leaves: Bool)] = {
        let nan = Float.nan
        let off = -Float.infinity
        return [
            ([nan, nan], true, false), ([nan, off], true, false), ([nan, 1], true, true),
            ([off, off], true, false), ([off, 2], true, true),
            ([nan, nan], false, true), ([off, off], false, false), ([off, nan], false, true)
        ]
    }()

    @Test(arguments: choiceCases)
    func `a row leaves a choice only if something other than a ban or, under a ban, a NaN remains`(
        row: [Float], strict: Bool, leaves: Bool
    ) {
        #expect(LogitBias.leavesAChoice(in: row, strict: strict) == leaves)
    }
}
