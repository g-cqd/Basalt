import Testing

@testable import BasaltCore

/// Replays rows produced by running the official `Qwen3_5MoeTopKRouter` (transformers a672eb5, extracted unedited and
/// executed under torch; see Benchmarks/Comparison/evidence/qwen-moe-router-oracle) on seeded logit rows.
///
/// Each row is `<experts> <top-k> | <logits> | <selected ids> | <weights>`, every float as the hex of its binary32 bits.
/// Rows whose selection depends on a tie are excluded by the generator: backends differ on those and nothing here asserts
/// otherwise. Selected experts must match exactly; weights must agree to within the error upstream's own binary32
/// arithmetic allows (see `allowedRelativeError`).
///
/// The semantic controls are the mutants recorded in docs/diary/2026-10-25-11.md and -12.md: no renormalisation, reversed tie
/// order and a sigmoid gate each fail this suite or QwenMoERoutingTests.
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
            let selection = try row.logits.withUnsafeBufferPointer { buf in
                try QwenMoERouting.route(logits: unsafe buf.span, topK: row.topK)
            }
            if selection.experts != row.experts { mismatches.append(index) }
        }
        #expect(mismatches.isEmpty, "rows with a different selection: \(mismatches.prefix(10))")
    }

    /// Upstream's own arithmetic is binary32, and this code now follows its order (maximum, `exp(x - max)`, sum, one reciprocal,
    /// multiply; then sum of the selected and a division). What remains different is torch's vectorised `exp` and its lane-wise
    /// reductions. A weight whose logit is `z` below the maximum is sensitive to the `exp` input's rounding by about `|z| * 2^-24`,
    /// so the allowance grows with `|z|`: a few steps of 2^-23 plus that term. Exact parity is inside it (error zero).
    static func allowedRelativeError(logit: Float, maximum: Float) -> Double {
        (6 + abs(Double(logit) - Double(maximum)) / 2) * 0x1p-23
    }

    /// The error of one weight as a fraction of its allowance: at most one is accepted; zero means numerical equality.
    static func errorRatio(actual: Float, expected: Float, logit: Float, maximum: Float) -> Double {
        guard actual.isFinite, expected.isFinite, actual >= 0, expected >= 0 else { return .infinity }
        if expected == 0 { return actual == 0 ? 0 : .infinity }
        let error =
            abs(Double(actual) - Double(expected)) / Swift.max(Double(expected), Double(Float.leastNormalMagnitude))
        return error / allowedRelativeError(logit: logit, maximum: maximum)
    }

    private struct Report {
        var worstRatio = 0.0
        var worstRow = -1
        var exactWeights = 0
        var weights = 0
        var selectionMismatches: [Int] = []
    }

    private func replay(_ rows: [Row]) throws -> Report {
        var report = Report()
        for (index, row) in rows.enumerated() {
            let selection = try row.logits.withUnsafeBufferPointer { buf in
                try QwenMoERouting.route(logits: unsafe buf.span, topK: row.topK)
            }
            guard selection.experts == row.experts else {
                report.selectionMismatches.append(index)
                continue
            }
            let maximum = row.logits.max() ?? 0
            for ((expert, actual), expected) in zip(zip(selection.experts, selection.weights), row.weights) {
                let ratio = Self.errorRatio(
                    actual: actual, expected: expected, logit: row.logits[expert], maximum: maximum)
                report.weights += 1
                if actual.bitPattern == expected.bitPattern { report.exactWeights += 1 }
                if ratio > report.worstRatio { (report.worstRatio, report.worstRow) = (ratio, index) }
            }
        }
        return report
    }

    @Test func `every weight matches the official router within the error its binary32 arithmetic allows`() throws {
        let report = try replay(Self.parsed)
        #expect(
            report.worstRatio <= 1, "weight error is \(report.worstRatio) of the allowance at row \(report.worstRow)")
    }

    /// The pinned Qwen3.8-2.4T-A95B config (huggingface.co/Qwen/Qwen3.8-2.4T-A95B @ 207bd685, model type `qwen3_5_moe_text`)
    /// has 512 experts and 10 selected per token: the same router class at that width.
    @Test func `rows at the 512 expert width of the pinned Qwen3_8 configuration match the official router`() throws {
        let rows = Self.shapeRows.split(separator: "\n").compactMap { Row($0) }
        #expect(rows.count == Self.shapeRows.split(separator: "\n").count)
        #expect(rows.count == 7)
        #expect(rows.allSatisfy { $0.logits.count == 512 && $0.topK == 10 })
        let report = try replay(rows)
        #expect(report.selectionMismatches.isEmpty, "rows with a different selection: \(report.selectionMismatches)")
        #expect(
            report.worstRatio <= 1, "weight error is \(report.worstRatio) of the allowance at row \(report.worstRow)")
    }

    @Test func `nonfinite and nonzero masked weights cannot evade the oracle`() {
        #expect(
            Self.errorRatio(
                actual: -Float.leastNonzeroMagnitude, expected: Float.leastNonzeroMagnitude,
                logit: -104, maximum: 0) == .infinity)
        #expect(Self.errorRatio(actual: .nan, expected: 0.25, logit: 0, maximum: 0) == .infinity)
        #expect(Self.errorRatio(actual: 0.25, expected: .nan, logit: 0, maximum: 0) == .infinity)
        #expect(Self.errorRatio(actual: 0.25, expected: 0, logit: -.infinity, maximum: 0) == .infinity)
        #expect(Self.errorRatio(actual: Float.leastNonzeroMagnitude, expected: 0, logit: -104, maximum: 0) == .infinity)
    }

    @Test func `a replay with exact bit parity is accepted and reports zero error`() {
        for expected: Float in [1, 0.5, 4.0e-7, 3.0e-36, Float.leastNonzeroMagnitude, 0] {
            for logit: Float in [0, -3, -80] {
                let ratio = Self.errorRatio(actual: expected, expected: expected, logit: logit, maximum: 0)
                #expect(ratio == 0)
                #expect(ratio <= 1)
            }
        }
    }

    @Test func `the allowance grows with the distance below the maximum and still rejects a real disagreement`() {
        #expect(Self.allowedRelativeError(logit: 0, maximum: 0) == 6 * 0x1p-23)
        #expect(Self.allowedRelativeError(logit: -80, maximum: 0) == 46 * 0x1p-23)
        #expect(Self.allowedRelativeError(logit: -80, maximum: 0) > Self.allowedRelativeError(logit: -3, maximum: 0))
        let allowance = Float(Self.allowedRelativeError(logit: 0, maximum: 0))
        // A weight off by half the allowance is accepted, one off by twice the allowance is not.
        #expect(Self.errorRatio(actual: 1 + allowance / 2, expected: 1, logit: 0, maximum: 0) < 1)
        #expect(Self.errorRatio(actual: 1 + allowance * 2, expected: 1, logit: 0, maximum: 0) > 1)
        // A 1 % error, the size a missing renormalisation or a wrong gate makes, is far outside it at every distance.
        for logit: Float in [0, -3, -80] {
            #expect(Self.errorRatio(actual: 1.01, expected: 1, logit: logit, maximum: 0) > 1)
        }
    }
}
