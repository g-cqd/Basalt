import BasaltBackends
import BasaltCore
import Foundation
import Testing

@testable import BasaltMetal

/// Every shader-side decoder against ``BlockDequantiser``, weight for weight.
///
/// This suite is deliberately the strictest in the module. A GEMV sums its
/// weights, so a decoder that reads the right bytes into the wrong *positions*
/// still produces a plausible number and only shows up as a model that is fluent
/// and subtly wrong. Comparing the unpacked plane element by element cannot hide
/// that, and because both kernels call the same shader-side decoder, a pass here
/// covers the code the GEMV runs.
///
/// The tolerance is exact — `==` — and that is not optimism. Both sides read the
/// same bytes and both compute in fp32; the arithmetic is a handful of multiplies
/// and adds in the same order, so any difference is a layout bug rather than
/// rounding.
@Suite("Metal dequantise")
struct MetalDequantiseTests {
    @Test(arguments: MetalFixtures.ggufSchemes)
    func `every ggml packing unpacks exactly as the reference decoder does`(
        scheme: QuantisationScheme
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        // Four rows of eight blocks, so the fixture spans several super-blocks
        // and several rows without being slow.
        let inner = scheme.blockElementCount * 8
        let view = try MetalFixtures.tensor(shape: [inner, 4], scheme: scheme, seed: 11)

        var expected = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &expected)
        var actual = MutableTensor(dataType: .float32, shape: view.shape)
        try backend.dequantise(view, into: &actual)

        let want = try expected.toFloat32Array()
        let got = try actual.toFloat32Array()
        #expect(got.count == want.count)
        #expect(got == want, "\(scheme) decoded differently on the GPU")
    }

    @Test(arguments: MetalFixtures.mlxSchemes)
    func `every MLX width unpacks exactly as the reference decoder does`(
        scheme: QuantisationScheme
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let inner = scheme.blockElementCount * 8
        let view = try MetalFixtures.tensor(shape: [inner, 4], scheme: scheme, seed: 13)

        var expected = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &expected)
        var actual = MutableTensor(dataType: .float32, shape: view.shape)
        try backend.dequantise(view, into: &actual)

        #expect(try actual.toFloat32Array() == (try expected.toFloat32Array()))
    }

    /// The zero-copy wrap rounds the base pointer down to its page and passes
    /// the remainder to the kernel. A tensor that starts three bytes into an
    /// allocation is the case that catches an implementation which assumed the
    /// pointer it was handed was the pointer the GPU would see.
    @Test(arguments: MetalFixtures.ggufSchemes)
    func `a tensor at an unaligned offset decodes the same as an aligned one`(
        scheme: QuantisationScheme
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let inner = scheme.blockElementCount * 4
        let view = try MetalFixtures.misalignedTensor(
            shape: [inner, 3], scheme: scheme, seed: 17)

        var expected = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &expected)
        var actual = MutableTensor(dataType: .float32, shape: view.shape)
        try backend.dequantise(view, into: &actual)

        #expect(
            try actual.toFloat32Array() == (try expected.toFloat32Array()),
            "\(scheme) decoded differently when the tensor was not page-aligned")
    }

    /// The dense cases are in `supportedQuantisations` because the dense kernels
    /// read them, so a dispatcher may route an unpack of one here. It must
    /// widen rather than refuse.
    @Test func `an unquantised tensor widens rather than being refused`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let view = try MetalFixtures.tensor(
            shape: [64, 2], scheme: .none(.float16), seed: 19)
        var actual = MutableTensor(dataType: .float32, shape: view.shape)
        try backend.dequantise(view, into: &actual)

        var expected = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &expected)
        #expect(try actual.toFloat32Array() == (try expected.toFloat32Array()))
    }

    @Test func `a packing with no kernel is refused by name`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let scheme = QuantisationScheme.opaque(
            name: "iq2_xxs", blockElementCount: 256, blockByteCount: 66)
        let view = try MetalFixtures.tensor(shape: [256, 1], scheme: scheme, seed: 23)
        var output = MutableTensor(dataType: .float32, shape: view.shape)
        #expect(throws: EngineError.self) {
            try backend.dequantise(view, into: &output)
        }
    }
}
