import BasaltBackends
import BasaltCore
import Foundation

@testable import BasaltMPS
@testable import BasaltMPSGraph

/// Operands for both Metal Performance Shaders backends, the oracle they are
/// judged against, and the metric that judges them.
///
/// One fixture set for two targets, because they are separate targets for a
/// reason that has nothing to do with arithmetic — only one of them names a
/// private key — and judging them by different standards would hide exactly the
/// difference worth knowing about.
///
/// ### The metric and the tolerance
/// Backward error, `|produced − oracle| / Σₜ |aₜ · bₜ|`, for the reason the other
/// suites use it: per-element relative error is meaningless near a cancellation
/// and this is not.
///
/// ``tolerance`` is 1e-5. Both APIs accumulate in fp32 even with fp16 operands,
/// which is verified here rather than assumed — summing 4095 ones returns exactly
/// `4095.0`, which fp16 cannot represent — and both are given an fp32 result, MPS
/// by an fp32 result matrix and MPSGraph by a cast node. So the only difference
/// from the oracle is summation order: about `√k · ε` with `ε = 2⁻²⁴`, or 3.8e-6
/// at the largest `k` here. A missing transpose or a wrong row stride moves the
/// metric to order 1, and the fixtures are mixed-sign so neither can pass by
/// symmetry.
enum MPSFixtures {
    static let tolerance = 1e-5

    static func matrixBackend() -> MPSMatrixBackend? {
        MPSMatrixBackend.probe(calibration: .appleM1).backend as? MPSMatrixBackend
    }

    static func graphBackend(_ placement: MPSGraphPlacement = .gpu) -> MPSGraphBackend? {
        MPSGraphBackend.probe(placement: placement, calibration: .appleM1).backend
            as? MPSGraphBackend
    }

    /// `rows` rows of `columns`, deterministic, mixed-sign, exact in both
    /// precisions.
    ///
    /// - Complexity: O(*rows* · *columns*).
    static func tensor(
        rows: Int, columns: Int, seed: Int, type: TensorDataType = .float16,
        name: String = "fixture"
    ) throws -> TensorView {
        var bytes = Data(capacity: rows * columns * type.byteWidth)
        for index in 0..<(rows * columns) {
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
        (0..<(rows * columns)).map { Float(Self.value(index: $0, seed: seed)) }
    }

    private static func value(index: Int, seed: Int) -> Double {
        Double((index &* 7 &+ seed &* 13) % 17 - 8) / 8
    }

    /// Runs one product on `backend` and returns its worst backward error against
    /// ``ReferenceBackend``.
    ///
    /// - Complexity: O(*m* · *n* · *k*) on each side.
    static func disagreement(
        _ backend: any ComputeBackend, rows: Int, columns: Int, inner: Int,
        type: TensorDataType = .float16, bias: TensorView? = nil
    ) throws -> Double {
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
        for row in 0..<rows {
            for column in 0..<columns {
                var magnitude = 0.0
                for step in 0..<inner {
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

    /// A weight tensor whose bytes start at a deliberately awkward offset inside
    /// a larger allocation.
    ///
    /// The case the zero-copy path exists for and the one a naive implementation
    /// gets wrong: `makeBuffer(bytesNoCopy:)` demands a page-aligned pointer, and
    /// a tensor inside a mapped GGUF starts wherever the header left it, so the
    /// base is rounded down to its page and the remainder becomes an offset.
    ///
    /// - Parameter lead: bytes of padding before the tensor. Both values matter
    ///   and they exercise different code. An even lead lands on an fp16 element
    ///   boundary and takes the wrapping path; an odd one cannot, because
    ///   `MPSMatrix`'s offset is in bytes but must sit on an element boundary, and
    ///   the backend has to notice and copy rather than read every value
    ///   straddling two neighbours.
    /// - Complexity: O(*rows* · *columns*).
    static func misalignedTensor(
        rows: Int, columns: Int, seed: Int, lead: Int = 3
    ) throws -> TensorView {
        let needed = rows * columns * 2
        var backing = Data(count: lead)
        let payload = try tensor(rows: rows, columns: columns, seed: seed)
        backing.append(payload.bytes)
        backing.append(Data(count: 4096))
        let start = backing.startIndex + lead
        let descriptor = try TensorDescriptor(
            name: "misaligned", shape: try TensorShape([columns, rows]),
            quantisation: .none(.float16), dataOffset: 0)
        return try TensorView(descriptor: descriptor, bytes: backing[start..<(start + needed)])
    }

    /// Shapes worth checking: a decode step, a small square, an oblong off every
    /// tile boundary, and one wide enough that a wrong row stride cannot hide.
    static let shapes: [(rows: Int, columns: Int, inner: Int)] = [
        (1, 128, 256), (8, 8, 8), (37, 53, 100), (64, 192, 320),
    ]
}
