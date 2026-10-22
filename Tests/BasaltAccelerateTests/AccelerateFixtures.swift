import BasaltBackends
import BasaltCore
import Foundation

@testable import BasaltAccelerate

/// Operands for the BNNS tests, the oracle they are judged against, and the
/// metric that judges them.
///
/// ### The metric, and why it is backward error
/// Every disagreement is `|BNNS − oracle| / Σₜ |aₜ · bₜ|`: the absolute error
/// over the magnitude the dot product actually summed. Per-element *relative*
/// error is the wrong statistic for a reduction — near a cancellation the true
/// result is tiny and any two correct implementations disagree by an enormous
/// relative amount — and dividing by what was summed asks the question that has
/// an answer.
///
/// ### The tolerance, and why it is that number
/// Both sides accumulate in fp32. That is verified rather than assumed: summing
/// 4095 ones through the fp16 path returns exactly `4095.0`, a value fp16 cannot
/// hold, so the multiplier's precision does not bound the accumulator's. Both
/// sides also read the same operand values — the fixtures are exact in fp16 and
/// in fp32 — so the only difference is summation order, which for a length-`k`
/// fp32 sum is about `√k · ε` in practice with `ε = 2⁻²⁴ ≈ 5.96e-8`.
///
/// ``tolerance`` is 1e-5, the same figure the coprocessor suite uses and for the
/// same derivation. Any *layout* fault — a missing transpose, a wrong row stride,
/// a bias added per column — moves this metric to order 1, and the fixtures are
/// mixed-sign so none of them can pass by symmetry.
enum AccelerateFixtures {
    static let tolerance = 1e-5

    static func backend() -> AccelerateBackend? {
        AccelerateBackend.probe(calibration: .appleM1).backend as? AccelerateBackend
    }

    /// `rows` rows of `columns`, deterministic, mixed-sign, and exact in both
    /// precisions so the fixture contributes no error of its own.
    ///
    /// - Complexity: O(*rows* · *columns*).
    static func tensor(
        rows: Int, columns: Int, seed: Int, type: TensorDataType = .float16,
        name: String = "fixture"
    ) throws -> TensorView {
        var bytes = Data(capacity: rows * columns * type.byteWidth)
        for index in 0 ..< (rows * columns) {
            let value = Self.value(index: index, seed: seed)
            if type == .float16 {
                let pattern = Float16(value).bitPattern
                bytes.append(UInt8(truncatingIfNeeded: pattern))
                bytes.append(UInt8(truncatingIfNeeded: pattern >> 8))
            } else {
                let pattern = Float(value).bitPattern
                for shift in stride(from: 0, to: 32, by: 8) {
                    bytes.append(UInt8(truncatingIfNeeded: pattern >> UInt32(shift)))
                }
            }
        }
        let descriptor = try TensorDescriptor(
            name: name, shape: try TensorShape([columns, rows]),
            quantisation: .none(type), dataOffset: 0)
        return try TensorView(descriptor: descriptor, bytes: bytes)
    }

    static func values(rows: Int, columns: Int, seed: Int) -> [Float] {
        (0 ..< (rows * columns)).map { Float(Self.value(index: $0, seed: seed)) }
    }

    private static func value(index: Int, seed: Int) -> Double {
        Double((index &* 7 &+ seed &* 13) % 17 - 8) / 8
    }

    /// Runs one product through BNNS and returns its worst backward error
    /// against ``ReferenceBackend``.
    ///
    /// - Complexity: O(*m* · *n* · *k*) on each side.
    static func disagreement(
        rows: Int, columns: Int, inner: Int, type: TensorDataType = .float16,
        bias: TensorView? = nil
    ) throws -> Double? {
        guard let backend = backend() else { return nil }
        let input = try tensor(rows: rows, columns: inner, seed: 1, type: type, name: "x")
        let weights = try tensor(rows: columns, columns: inner, seed: 5, type: type, name: "w")
        let request = try MatrixMultiplyRequest(input: input, weights: weights, bias: bias)
        var produced = MutableTensor(dataType: .float32, shape: request.outputShape)
        try backend.matrixMultiply(request, into: &produced)

        var expected = MutableTensor(dataType: .float32, shape: request.outputShape)
        try ReferenceBackend().matrixMultiply(request, into: &expected)
        return backwardError(
            try produced.toFloat32Array(), against: try expected.toFloat32Array(),
            left: values(rows: rows, columns: inner, seed: 1),
            right: values(rows: columns, columns: inner, seed: 5),
            rows: rows, columns: columns, inner: inner)
    }

    /// - Complexity: O(*m* · *n* · *k*).
    static func backwardError(
        _ produced: [Float], against expected: [Float],
        left: [Float], right: [Float], rows: Int, columns: Int, inner: Int
    ) -> Double {
        var worst = 0.0
        for row in 0 ..< rows {
            for column in 0 ..< columns {
                var magnitude = 0.0
                for step in 0 ..< inner {
                    magnitude += abs(
                        Double(left[row * inner + step]) * Double(right[column * inner + step]))
                }
                let index = row * columns + column
                let error = abs(Double(produced[index]) - Double(expected[index]))
                worst = Swift.max(worst, error / Swift.max(magnitude, 1e-9))
            }
        }
        return worst
    }

    /// Shapes worth checking: a decode step, a square, a prime-ish oblong, and a
    /// shape wide enough that a wrong row stride cannot stay hidden.
    static let shapes: [(rows: Int, columns: Int, inner: Int)] = [
        (1, 128, 256), (8, 8, 8), (37, 53, 100), (64, 192, 320)
    ]
}
