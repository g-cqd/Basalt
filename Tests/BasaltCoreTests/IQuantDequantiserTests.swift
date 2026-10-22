import Testing

import struct Foundation.Data

@testable import BasaltCore

/// Bit-exactness against `ggml` for the five packings a `IQ2_M` mix is made of.
///
/// **Why bit-exact and not "close".** Every other numerical test in this package
/// compares within a tolerance, because every other numerical result is the sum
/// of a thousand products and the summation order is the backend's business.
/// Dequantisation is not that. It is a table lookup and two multiplications per
/// weight, with no accumulation and no reassociation available, so the answer is
/// *determined* — and any tolerance at all would admit a decoder that reads the
/// right bytes and the wrong lattice point, which is precisely the failure a
/// codebook format makes easy and impossible to notice downstream.
///
/// So the assertion is on `bitPattern`. See ``IQuantGoldenVectors`` for why that
/// is stronger than `==` on `Float`.
@Suite("i-quant dequantisation")
struct IQuantDequantiserTests {
    // MARK: - Fixture decoding

    /// A hex string as bytes.
    private func bytes(_ hex: String) throws -> [UInt8] {
        try #require(hex.count % 2 == 0)
        var out: [UInt8] = []
        out.reserveCapacity(hex.count / 2)
        var index = hex.startIndex
        while index < hex.endIndex {
            let next = hex.index(index, offsetBy: 2)
            out.append(try #require(UInt8(hex[index ..< next], radix: 16)))
            index = next
        }
        return out
    }

    /// A hex string of little-endian fp32 bit patterns as floats.
    private func floats(_ hex: String) throws -> [Float] {
        let raw = try bytes(hex)
        try #require(raw.count % 4 == 0)
        return stride(from: 0, to: raw.count, by: 4)
            .map { offset in
                let bits =
                    UInt32(raw[offset]) | UInt32(raw[offset + 1]) << 8
                    | UInt32(raw[offset + 2]) << 16 | UInt32(raw[offset + 3]) << 24
                return Float(bitPattern: bits)
            }
    }

    private func decode(_ scheme: QuantisationScheme, _ raw: [UInt8], count: Int) throws -> [Float] {
        let descriptor = try TensorDescriptor(
            name: "fixture", shape: TensorShape([count]), quantisation: scheme, dataOffset: 0)
        let view = try TensorView(descriptor: descriptor, bytes: Data(raw))
        var output = MutableTensor(dataType: .float32, shape: try TensorShape([count]))
        try BlockDequantiser.dequantise(view, into: &output)
        return try output.toFloat32Array()
    }

    /// Decodes a golden case and reports every weight whose bits differ.
    private func check(
        _ scheme: QuantisationScheme, input: String, expected: String,
        _ comment: Comment, sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        let want = try floats(expected)
        let got = try decode(scheme, try bytes(input), count: want.count)
        try #require(got.count == want.count, sourceLocation: sourceLocation)
        let wrong = (0 ..< want.count).filter { got[$0].bitPattern != want[$0].bitPattern }
        let report =
            "\(comment.description): \(wrong.count) of \(want.count) weights differ, first at "
            + "\(wrong.first.map(String.init) ?? "-")"
        #expect(wrong.isEmpty, Comment(rawValue: report), sourceLocation: sourceLocation)
    }

    // MARK: - Golden vectors

    @Test func `Q3_K decodes bit-exactly, negative zeroes included`() throws {
        try check(
            .q3_K, input: IQuantGoldenVectors.q3KInput,
            expected: IQuantGoldenVectors.q3KExpected, "Q3_K")
    }

    @Test func `IQ2_S decodes bit-exactly against ggml`() throws {
        try check(
            .iq2_S, input: IQuantGoldenVectors.iq2SInput,
            expected: IQuantGoldenVectors.iq2SExpected, "IQ2_S")
    }

    @Test func `IQ3_XXS decodes bit-exactly against ggml`() throws {
        try check(
            .iq3_XXS, input: IQuantGoldenVectors.iq3XXSInput,
            expected: IQuantGoldenVectors.iq3XXSExpected, "IQ3_XXS")
    }

    @Test func `IQ3_S decodes bit-exactly against ggml`() throws {
        try check(
            .iq3_S, input: IQuantGoldenVectors.iq3SInput,
            expected: IQuantGoldenVectors.iq3SExpected, "IQ3_S")
    }

    @Test func `IQ4_XS decodes bit-exactly against ggml`() throws {
        try check(
            .iq4_XS, input: IQuantGoldenVectors.iq4XSInput,
            expected: IQuantGoldenVectors.iq4XSExpected, "IQ4_XS")
    }

    // MARK: - Block geometry

    /// The block sizes are what let a file's own offsets be checked, so they are
    /// asserted separately from any decoding: a wrong size makes every tensor
    /// after the first one unreadable, which is a different and louder failure
    /// than a wrong lattice point.
    @Test(
        arguments: [
            (QuantisationScheme.q3_K, 110), (.iq2_S, 82), (.iq3_XXS, 98),
            (.iq3_S, 110), (.iq4_XS, 136)
        ])
    func `each new packing states ggml's own block size`(
        scheme: QuantisationScheme, bytes: Int
    ) {
        #expect(scheme.blockElementCount == 256)
        #expect(scheme.blockByteCount == bytes)
    }

    /// `IQ2_S` is the reason this work exists: 143 of the checkpoint's 720
    /// tensors carry it, and at 2.5625 bits per weight it is below every rate
    /// the package previously implemented.
    @Test func `IQ2_S is the sub-3-bit rate the package used to decline`() {
        #expect(QuantisationScheme.iq2_S.bitsPerWeight < 3)
        #expect(QuantisationScheme.iq3_XXS.bitsPerWeight < 3.1)
    }
}
