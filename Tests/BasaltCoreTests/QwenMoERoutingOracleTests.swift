import Testing

@testable import BasaltCore

/// Replays rows produced by running the official `Qwen3_5MoeTopKRouter` (transformers a672eb5, extracted unedited and
/// executed under torch; see Benchmarks/Comparison/evidence/qwen-moe-router-oracle) on seeded logit rows.
///
/// Each row is `<experts> <top-k> | <logits> | <selected ids> | <weights>`, every float as the hex of its binary32 bits.
/// Rows whose selection depends on a tie are excluded by the generator: backends differ on those and nothing here asserts
/// otherwise. Selected experts must match exactly; weights must agree to within the error upstream's own binary32
/// arithmetic allows (see `allowedRelativeError`).
@Suite("Qwen MoE routing against the official router")
struct QwenMoERoutingOracleTests {
    private struct Row {
        let logits: [Float]
        let topK: Int
        let experts: [Int]
        let weights: [Float]

        init?(_ line: Substring) {
            let parts = line.split(separator: "|", omittingEmptySubsequences: false)
            guard parts.count == 4 else { return nil }
            let header = parts[0].split(separator: " ")
            guard header.count == 2, let count = Int(header[0]), let topK = Int(header[1]) else { return nil }
            func floats(_ text: Substring) -> [Float]? {
                let words = text.split(separator: " ")
                let values = words.compactMap { UInt32($0, radix: 16).map(Float.init(bitPattern:)) }
                return values.count == words.count ? values : nil
            }
            guard let logits = floats(parts[1]), let weights = floats(parts[3]), logits.count == count else {
                return nil
            }
            let experts = parts[2].split(separator: " ").compactMap { Int($0) }
            guard experts.count == topK, weights.count == topK else { return nil }
            self.logits = logits
            self.topK = topK
            self.experts = experts
            self.weights = weights
        }
    }

    private static let parsed: [Row] = rows.split(separator: "\n").compactMap { Row($0) }

    @Test func `the fixture parses completely and covers the distinctions it is meant to`() {
        #expect(Self.parsed.count == Self.rows.split(separator: "\n").count)
        #expect(Self.parsed.count >= 200)
        #expect(Self.parsed.contains { $0.logits.contains(-.infinity) })
        #expect(Self.parsed.contains { $0.topK == $0.logits.count })
        #expect(Self.parsed.contains { $0.logits.count == 256 })
        #expect(Self.parsed.contains { $0.logits.contains { abs($0) > 1e30 && $0.isFinite } })
    }

    @Test func `every selected expert matches the official router exactly`() throws {
        var mismatches: [Int] = []
        for (index, row) in Self.parsed.enumerated() {
            let selection = try QwenMoERouting.route(logits: row.logits.span, topK: row.topK)
            if selection.experts != row.experts { mismatches.append(index) }
        }
        #expect(mismatches.isEmpty, "rows with a different selection: \(mismatches.prefix(10))")
    }

    /// Upstream subtracts the row maximum in binary32, so a weight whose logit is `z` below the maximum carries an exponent
    /// error of up to `|z| * 2^-24` (half a binary32 step of `z`), which is a relative error of that size in the weight; the
    /// exponential, the sum and the division add a few steps of 2^-23. This code takes the difference in double precision, so
    /// the distance to upstream is upstream's own error. The bound below is that analysis, and the second test requires it to
    /// be tight enough to mean something.
    private func allowedRelativeError(logit: Float, maximum: Float) -> Double {
        (6 + abs(Double(logit) - Double(maximum)) / 2) * 0x1p-23
    }

    private func worstRatio() throws -> (ratio: Double, row: Int) {
        var worst = (ratio: 0.0, row: -1)
        for (index, row) in Self.parsed.enumerated() {
            let selection = try QwenMoERouting.route(logits: row.logits.span, topK: row.topK)
            guard selection.experts == row.experts else { return (.infinity, index) }
            let maximum = row.logits.max() ?? 0
            for ((expert, actual), expected) in zip(zip(selection.experts, selection.weights), row.weights) {
                let error =
                    abs(Double(actual) - Double(expected))
                    / Swift.max(Double(expected), Double(Float.leastNormalMagnitude))
                let ratio = error / allowedRelativeError(logit: row.logits[expert], maximum: maximum)
                if ratio > worst.ratio { worst = (ratio, index) }
            }
        }
        return worst
    }

    @Test func `every weight matches the official router within the error its binary32 arithmetic allows`() throws {
        let worst = try worstRatio()
        #expect(worst.ratio <= 1, "weight error is \(worst.ratio) of the allowance at row \(worst.row)")
    }

    /// A bound that nothing approaches would accept a wrong formula; the closest row must use at least a tenth of it.
    @Test func `the allowance is not so loose that it would hide a different formula`() throws {
        let worst = try worstRatio()
        #expect(worst.ratio >= 0.1, "closest row uses only \(worst.ratio) of the allowance")
    }
}
