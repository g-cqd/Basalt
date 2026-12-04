import BasaltCore
import Foundation
import Testing

@testable import BasaltMetal

/// Operands for the GPU tests, and the one place a backend is built.
///
/// Every test here needs a device, and a machine without one must skip rather
/// than fail — the package builds on hosts with no GPU. ``backend`` is the
/// single seam that decides.
enum MetalFixtures {
    /// The backend, or `nil` on a machine with no Metal device.
    ///
    /// Built per call rather than cached in a `static let`: pipeline creation is
    /// a few milliseconds and caching it in a global would need a lock that
    /// buys nothing at this cadence.
    /// Where the comparison checkpoints are kept: outside the repository, because a 100 MB model has no place
    /// in git, and discovered rather than required.
    static let models = URL(fileURLWithPath: "/tmp/basalt-models")

    /// Cancels the calling test, naming the file, unless `url` exists. Cancelled rather than returned from, so a
    /// run says what it did not test: a test that quietly returns is reported as a pass.
    static func requireCheckpoint(_ url: URL) throws {
        guard FileManager.default.fileExists(atPath: url.path) else {
            try Test.cancel("fixture missing: \(url.path)")
        }
    }

    /// The checkpoints among `names` that exist, for a test that reports on each. Cancels the test when none do,
    /// naming them all, and otherwise runs on the ones present, so a machine with one model still measures it.
    static func present(_ names: [String]) throws -> [String] {
        let found = names.filter {
            FileManager.default.fileExists(atPath: models.appendingPathComponent($0).path)
        }
        guard !found.isEmpty else {
            try Test.cancel(
                "fixture missing: none of \(names.joined(separator: ", ")) in \(models.path)")
        }
        return found
    }

    static func backend() -> MetalBackend? {
        MetalBackend.probe(calibration: .appleM1).backend as? MetalBackend
    }

    /// A tensor of `shape` in `scheme`, filled deterministically.
    ///
    /// The byte pattern is bounded below 0x40 for the same reason the benchmark
    /// fixtures bound theirs: whichever pair of bytes a packing reads as an fp16
    /// scale must be finite, because a NaN scale would make every comparison
    /// against the oracle vacuously pass.
    ///
    /// - Complexity: O(*n*) in bytes.
    static func tensor(
        shape: [Int], scheme: QuantisationScheme, seed: UInt64, name: String = "fixture"
    ) throws -> TensorView {
        let tensorShape = try TensorShape(shape)
        let descriptor = try TensorDescriptor(
            name: name, shape: tensorShape, quantisation: scheme, dataOffset: 0)
        let bytes = pattern(count: descriptor.byteCount, seed: seed)
        guard scheme.auxiliaryBytesPerBlock > 0 else {
            return try TensorView(descriptor: descriptor, bytes: bytes)
        }
        let groups = descriptor.elementCount / scheme.blockElementCount
        let planeBytes = groups * (scheme.auxiliaryBytesPerBlock / 2)
        return try TensorView(
            descriptor: descriptor, bytes: bytes,
            scales: pattern(count: planeBytes, seed: seed &+ 1),
            biases: pattern(count: planeBytes, seed: seed &+ 2))
    }

    /// A tensor whose bytes sit at a deliberately awkward offset inside a larger
    /// allocation.
    ///
    /// This is the case the zero-copy path exists for and the one a naive
    /// implementation gets wrong: `makeBuffer(bytesNoCopy:)` demands a
    /// page-aligned pointer, and a tensor inside a mapped GGUF starts wherever
    /// the header left it. The slice is taken from a buffer several pages long
    /// so that rounding the base down to its page lands strictly inside the same
    /// allocation.
    ///
    /// - Complexity: O(*n*) in bytes.
    static func misalignedTensor(
        shape: [Int], scheme: QuantisationScheme, seed: UInt64
    ) throws -> TensorView {
        let tensorShape = try TensorShape(shape)
        let descriptor = try TensorDescriptor(
            name: "misaligned", shape: tensorShape, quantisation: scheme, dataOffset: 0)
        // 3 is coprime with the page size and with every block size here, so the
        // slice starts inside a page on any of them.
        let lead = 3
        let backing = pattern(count: descriptor.byteCount + lead + 4096, seed: seed)
        let start = backing.startIndex + lead
        return try TensorView(
            descriptor: descriptor,
            bytes: backing[start ..< (start + descriptor.byteCount)])
    }

    /// Deterministic bytes, each below 0x40.
    static func pattern(count: Int, seed: UInt64) -> Data {
        var state = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        var bytes = Data(count: count)
        for index in 0 ..< count {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            bytes[index] = UInt8(truncatingIfNeeded: state >> 33) & 0x3F
        }
        return bytes
    }

    /// The packings whose kernels are checked against the reference decoders.
    ///
    /// Every ggml packing the shaders implement, plus the two MLX widths. Listed
    /// once so a new kernel cannot be added without a correctness case.
    static let ggufSchemes: [QuantisationScheme] = [
        .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q2_K, .q3_K, .q4_K, .q5_K, .q6_K,
        .iq4_NL, .iq4_XS
    ]

    static let mlxSchemes: [QuantisationScheme] = [
        .mlxAffine(bits: 4, groupSize: 32),
        .mlxAffine(bits: 4, groupSize: 64),
        .mlxAffine(bits: 8, groupSize: 32),
        .mlxAffine(bits: 8, groupSize: 64)
    ]
}
