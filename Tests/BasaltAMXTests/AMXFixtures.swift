import BasaltBackends
import BasaltCore
import Foundation

@testable import BasaltAMX

/// Operands for the coprocessor tests, the oracle they are judged against, and
/// the metric that judges them.
///
/// ### The metric, and why it is backward error
/// Every disagreement here is measured as
/// `|coprocessor − oracle| / Σₜ |aₜ · bₜ|` — the absolute error divided by the
/// sum of the magnitudes the dot product actually added up. That is the same
/// statistic the 42 self-checks in the reference program used, which is what
/// makes those checks portable to this suite rather than merely re-invented.
///
/// It is the right denominator for a reduction and a per-element relative error
/// is the wrong one. Near a cancellation the true result is tiny and any
/// implementation disagrees with any other by an enormous *relative* amount
/// while both are correct to the last bit they could have kept; dividing by the
/// magnitude that was summed asks the question that has an answer.
///
/// ### The tolerance, and why it is that number
/// Both sides accumulate in fp32 and both read the *same* fp16 operands — the
/// fixtures below are exactly representable in fp16, and ``ReferenceBackend``
/// widens rather than rounds — so the only thing that differs is summation
/// order. A length-`k` sum in fp32 sits within `k · ε` of exact in the worst
/// case and about `√k · ε` in practice, with `ε = 2⁻²⁴ ≈ 5.96e-8`; two such sums
/// differ by at most twice that. At the largest `k` used here, 1024, the
/// practical figure is about 3.8e-6 and the worst case 1.2e-4.
///
/// ``tolerance`` is 1e-5: comfortably above the practical figure, below the
/// worst case, and four to six orders of magnitude below what any *layout* fault
/// produces. A transposed operand, a wrong row stride or a mispacked panel moves
/// this metric to order 1 — the fixtures are mixed-sign precisely so that a
/// transposition cannot pass by symmetry.
enum AMXFixtures {
    /// Largest tolerated disagreement, relative to the magnitude summed.
    static let tolerance = 1e-5

    /// The backend, or `nil` on a part with no coprocessor.
    ///
    /// Built per call rather than cached: construction is a cached SIGILL probe
    /// and a dictionary lookup. The *worker thread* is a singleton and is not
    /// rebuilt, which is the thing that would matter.
    static func backend() -> AMXBackend? {
        AMXBackend.probe(calibration: .appleM1).backend as? AMXBackend
    }

    /// `rows` rows of `columns`, dense fp16, deterministic and mixed-sign.
    ///
    /// Every value is a multiple of 1/8 in [-1, 1], so it is exact in fp16 *and*
    /// in fp32 and the fixture itself contributes no error to the comparison.
    /// Mixed sign matters more than it looks: a non-negative fixture makes a
    /// transposed weight matrix produce a plausible number, and this suite exists
    /// to make that impossible.
    ///
    /// - Complexity: O(*rows* · *columns*).
    static func tensor(
        rows: Int, columns: Int, seed: Int, name: String = "fixture"
    ) throws -> TensorView {
        // Built by appending bit patterns rather than through a bound pointer:
        // a fixture is not a hot path, and the suite has no business spending an
        // `unsafe` on one.
        var bytes = Data(capacity: rows * columns * 2)
        for index in 0..<(rows * columns) {
            let pattern = Float16(Self.value(index: index, seed: seed)).bitPattern
            bytes.append(UInt8(truncatingIfNeeded: pattern))
            bytes.append(UInt8(truncatingIfNeeded: pattern >> 8))
        }
        let descriptor = try TensorDescriptor(
            name: name, shape: try TensorShape([columns, rows]),
            quantisation: .none(.float16), dataOffset: 0)
        return try TensorView(descriptor: descriptor, bytes: bytes)
    }

    /// The same values as ``tensor(rows:columns:seed:name:)``, as `Float`.
    ///
    /// - Complexity: O(*rows* · *columns*).
    static func values(rows: Int, columns: Int, seed: Int) -> [Float] {
        (0..<(rows * columns)).map { Float(Self.value(index: $0, seed: seed)) }
    }

    /// One fixture value: a multiple of 1/8 in [-1, 1].
    private static func value(index: Int, seed: Int) -> Double {
        Double((index &* 7 &+ seed &* 13) % 17 - 8) / 8
    }

    /// What ``ReferenceBackend`` says the product is.
    ///
    /// The oracle is run through the same ``MatrixMultiplyRequest`` the backend
    /// under test is given, so the two agree on the shape by construction and any
    /// disagreement is arithmetic rather than interpretation.
    ///
    /// - Complexity: O(*m* · *n* · *k*).
    static func oracle(_ request: MatrixMultiplyRequest) throws -> [Float] {
        var expected = MutableTensor(dataType: .float32, shape: request.outputShape)
        try ReferenceBackend().matrixMultiply(request, into: &expected)
        return try expected.toFloat32Array()
    }

    /// Worst backward error between `produced` and `expected`.
    ///
    /// - Parameters:
    ///   - left: `m` rows of `k`.
    ///   - right: `n` rows of `k` — the engine's weight layout, not its transpose.
    /// - Complexity: O(*m* · *n* · *k*).
    static func backwardError(
        _ produced: [Float], against expected: [Float],
        left: [Float], right: [Float], rows: Int, columns: Int, inner: Int
    ) -> Double {
        var worst = 0.0
        for row in 0..<rows {
            for column in 0..<columns {
                var magnitude = 0.0
                for step in 0..<inner {
                    magnitude += abs(
                        Double(left[row * inner + step]) * Double(right[column * inner + step]))
                }
                let index = row * columns + column
                let error = abs(Double(produced[index]) - Double(expected[index]))
                // A row of exact zeroes has nothing to be relative to; the
                // absolute error is then the only honest statistic.
                worst = Swift.max(worst, error / Swift.max(magnitude, 1e-9))
            }
        }
        return worst
    }

    /// Runs one product on the coprocessor and returns its worst backward error
    /// against the oracle.
    ///
    /// - Complexity: O(*m* · *n* · *k*) on each side.
    static func disagreement(
        rows: Int, columns: Int, inner: Int, bias: TensorView? = nil
    ) throws -> Double? {
        guard let backend = backend() else { return nil }
        let input = try tensor(rows: rows, columns: inner, seed: 1, name: "x")
        let weights = try tensor(rows: columns, columns: inner, seed: 5, name: "w")
        let request = try MatrixMultiplyRequest(input: input, weights: weights, bias: bias)
        var produced = MutableTensor(dataType: .float32, shape: request.outputShape)
        try backend.matrixMultiply(request, into: &produced)
        return backwardError(
            try produced.toFloat32Array(), against: try oracle(request),
            left: values(rows: rows, columns: inner, seed: 1),
            right: values(rows: columns, columns: inner, seed: 5),
            rows: rows, columns: columns, inner: inner)
    }

    /// The shapes the reference program's self-checks used, plus two this engine
    /// cares about that it did not: a single-token decode step, and a shape whose
    /// every extent is off a tile boundary.
    static let shapes: [(rows: Int, columns: Int, inner: Int)] = [
        (32, 32, 32), (64, 64, 64), (100, 37, 53), (129, 256, 300), (7, 64, 40), (1, 96, 128),
    ]
}
