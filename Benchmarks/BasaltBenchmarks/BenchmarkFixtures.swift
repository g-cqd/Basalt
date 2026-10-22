import BasaltCore
import Foundation

/// Operands for the kernel benchmarks.
///
/// Synthetic rather than loaded from a model, so the numbers do not depend on
/// a 100 MB file being present and so the shapes can be chosen to isolate one
/// effect at a time. The bit patterns are deterministic and bounded so that
/// whichever bytes a packing reads as an fp16 scale are finite — a denormal or
/// a NaN would change the arithmetic's speed on some units and turn the
/// measurement into a measurement of the fixture.
enum BenchmarkFixtures {
    /// A tensor of `shape` in `scheme`, filled deterministically.
    ///
    /// - Complexity: O(*n*) in bytes, once, outside any measured region.
    static func tensor(
        shape: [Int], scheme: QuantisationScheme, seed: UInt64
    ) throws(EngineError) -> TensorView {
        let tensorShape = try TensorShape(shape)
        let descriptor = try TensorDescriptor(
            name: "benchmark", shape: tensorShape, quantisation: scheme, dataOffset: 0)
        let bytes = pattern(count: descriptor.byteCount, seed: seed)

        guard scheme.auxiliaryBytesPerBlock > 0 else {
            return try TensorView(descriptor: descriptor, bytes: bytes)
        }
        // MLX keeps its scales and biases outside the block, so a fixture for it
        // needs all three planes.
        let groups = descriptor.elementCount / scheme.blockElementCount
        let planeBytes = groups * (scheme.auxiliaryBytesPerBlock / 2)
        return try TensorView(
            descriptor: descriptor, bytes: bytes,
            scales: pattern(count: planeBytes, seed: seed &+ 1),
            biases: pattern(count: planeBytes, seed: seed &+ 2))
    }

    /// Deterministic bytes, each below 0x40.
    ///
    /// The bound keeps every fp16 that can be assembled from a pair of them
    /// finite: the exponent field cannot reach all-ones, so no block decodes to
    /// an infinity or a NaN whatever it treats as its scale.
    private static func pattern(count: Int, seed: UInt64) -> Data {
        var state = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        var bytes = Data(count: count)
        for index in 0 ..< count {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            bytes[index] = UInt8(truncatingIfNeeded: state >> 33) & 0x3F
        }
        return bytes
    }
}
