import BasaltCore
import Foundation

/// Builders for tensors in tests, and the tolerances every comparison uses.
enum TensorFixtures {
    /// An fp32 tensor from values, innermost extent first.
    static func float32(_ values: [Float], shape: [Int]) throws -> TensorView {
        var bytes = Data(capacity: values.count * 4)
        for value in values {
            var pattern = value.bitPattern.littleEndian
            for _ in 0 ..< 4 {
                bytes.append(UInt8(truncatingIfNeeded: pattern))
                pattern >>= 8
            }
        }
        let descriptor = try TensorDescriptor(
            name: "fixture", shape: try TensorShape(shape), quantisation: .none(.float32),
            dataOffset: 0)
        return try TensorView(descriptor: descriptor, bytes: bytes)
    }

    /// An fp16 tensor from fp32 values, rounded on the way in.
    static func float16(_ values: [Float], shape: [Int]) throws -> TensorView {
        var bytes = Data(capacity: values.count * 2)
        for value in values {
            var pattern = Float16(value).bitPattern.littleEndian
            for _ in 0 ..< 2 {
                bytes.append(UInt8(truncatingIfNeeded: pattern))
                pattern >>= 8
            }
        }
        let descriptor = try TensorDescriptor(
            name: "fixture", shape: try TensorShape(shape), quantisation: .none(.float16),
            dataOffset: 0)
        return try TensorView(descriptor: descriptor, bytes: bytes)
    }

    /// A deterministic pseudo-random sequence.
    ///
    /// A 64-bit LCG rather than `SystemRandomNumberGenerator`: a failing
    /// numerical test has to be reproducible, and a seeded sequence in the test
    /// is simpler than a recorded fixture on disk.
    static func values(count: Int, seed: UInt64, scale: Float = 1) -> [Float] {
        var state = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        var output: [Float] = []
        output.reserveCapacity(count)
        for _ in 0 ..< count {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            let unit = Float(state >> 40) / Float(1 << 24)
            output.append((unit * 2 - 1) * scale)
        }
        return output
    }
}

/// The numerical tolerances this package compares against, stated once with the
/// reasoning, so no test invents its own.
///
/// Every number is an error *budget*, not an observation: it is what the
/// arithmetic permits, so a result inside it is correct and a result outside it
/// is a bug rather than noise.
enum Tolerance {
    /// Relative tolerance for an fp32 dot product of `terms` elements.
    ///
    /// Naive summation accumulates at most `terms * ε` relative error with
    /// `ε = 2^-24 ≈ 5.96e-8` for fp32. The factor of four is headroom for the
    /// operands' own rounding.
    static func float32DotProduct(terms: Int) -> Float {
        4 * Float(terms) * 5.96e-8
    }

    /// Relative tolerance when an operand was stored as fp16.
    ///
    /// fp16 has an 11-bit significand, so a stored value is already up to
    /// `2^-11 ≈ 4.88e-4` from the fp32 it came from. Nothing downstream can be
    /// closer than that, and a test demanding it would be testing the fixture.
    static let float16Storage: Float = 4.88e-4

    /// Absolute tolerance for a transcendental — `expf`, `tanhf`, `erff`.
    ///
    /// The platform's libm is correctly rounded to within an ulp or two; 1e-6
    /// is comfortably outside that and comfortably inside anything that would
    /// change a token.
    static let transcendental: Float = 1e-6

    /// Whether two values agree within `relative`, with an absolute floor so
    /// that values near zero do not demand impossible precision.
    static func agree(
        _ lhs: Float, _ rhs: Float, relative: Float, absolute: Float = 1e-6
    ) -> Bool {
        let difference = abs(lhs - rhs)
        if difference <= absolute { return true }
        return difference <= relative * max(abs(lhs), abs(rhs))
    }
}
