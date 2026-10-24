import Foundation
import Testing

@testable import BasaltCore

/// DRY against llama.cpp's own implementation.
///
/// The expected rows were produced by `llama_sampler_dry_apply` itself: the function, its context struct and the ring buffer it
/// uses are extracted verbatim from ggml-org/llama.cpp at the commit the comparison harness pins (c060ca974c773c7c3d17fd1b66dc9d312bc292c0,
/// `src/llama-sampler.cpp`), compiled standalone with clang++ behind four type shims, and run on 600 generated contexts
/// (`Benchmarks/Comparison/evidence/dry-llama-oracle/`: the driver, the generator and the extraction script, so the fixture can be rebuilt).
/// This is the one oracle here that does not share a line of reasoning with this implementation, so it is the one that decides what
/// "equal to llama.cpp" means; the quadratic references in the other suites are written from the definition and only agree with it.
///
/// Each line is `multiplier base allowedLength window vocabulary count history... breakerCount (length tokens...)... | expected row`.
/// A window of 1048576 stands for "the whole history" (the driver cannot pass nil), and `0` is a disabled window.
@Suite("DRY against llama.cpp's implementation")
struct DRYLlamaOracleTests {
    private struct Case {
        let penalty: DRYPenalty
        let history: [Int]
        let vocabulary: Int
        let expected: [Float]
    }

    private static func cases() -> [Case] {
        (firstHalf + "\n" + secondHalf).split(separator: "\n")
            .compactMap { line in
                let sides = line.split(separator: "|")
                guard sides.count == 2 else { return nil }
                var input = sides[0].split(separator: " ").makeIterator()
                func next() -> Substring { input.next() ?? "0" }
                let multiplier = Float(next()) ?? 0
                let base = Float(next()) ?? 1
                let allowed = Int(next()) ?? 0
                let window = Int(next()) ?? 0
                let vocabulary = Int(next()) ?? 0
                let history = (0 ..< (Int(next()) ?? 0)).map { _ in Int(next()) ?? 0 }
                let breakers = (0 ..< (Int(next()) ?? 0))
                    .map { _ -> [Int] in
                        (0 ..< (Int(next()) ?? 0)).map { _ in Int(next()) ?? 0 }
                    }
                let penalty = DRYPenalty(
                    multiplier: multiplier, base: base, allowedLength: allowed,
                    window: window >= 1 << 20 ? nil : window,
                    sequenceBreakers: breakers)
                return Case(
                    penalty: penalty, history: history, vocabulary: vocabulary,
                    expected: sides[1].split(separator: " ").compactMap { Float($0) })
            }
    }

    @Test func `the fixture parses to the cases it was generated from`() {
        let all = Self.cases()
        #expect(all.count == 600)
        #expect(all.allSatisfy { $0.expected.count == $0.vocabulary })
        // The suite must be able to see a penalty, and one at allowedLength 0, or agreement on all-zero rows proves nothing.
        #expect(all.contains { $0.expected.contains { $0 != 0 } })
        #expect(all.contains { $0.penalty.allowedLength == 0 && $0.expected.contains { $0 != 0 } })
    }

    @Test func `every row equals what llama.cpp computes`() {
        for (index, sample) in Self.cases().enumerated() {
            var row = [Float](repeating: 0, count: sample.vocabulary)
            sample.penalty.apply(to: &row, history: sample.history)
            for token in row.indices {
                let want = sample.expected[token]
                #expect(
                    abs(row[token] - want) <= 1e-4 + 1e-5 * abs(want),
                    "case \(index), token \(token): \(row[token]) against llama.cpp's \(want) for \(sample.penalty) on \(sample.history)"
                )
            }
        }
    }

    /// llama.cpp's worked example (its source comments): a b c c b c y a b c.
    @Test func `the worked example in llama.cpp's source`() {
        var row = [Float](repeating: 0, count: 5)
        DRYPenalty(multiplier: 0.8, base: 2, allowedLength: 2).apply(to: &row, history: [0, 1, 2, 2, 1, 2, 3, 0, 1, 2])
        #expect(row == [0, 0, -1.6, -0.8, 0])
    }
}
