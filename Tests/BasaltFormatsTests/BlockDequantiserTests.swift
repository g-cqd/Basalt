import BasaltCore
import Foundation
import Testing

@testable import BasaltFormats

/// Two independent kinds of evidence that the block layouts are right.
///
/// Hand-built vectors prove each layout in isolation: a block is assembled byte
/// by byte from a known intent and must decode back to it. That catches a wrong
/// offset but not a *consistently* wrong one — a reader that mirrors its own
/// writer agrees with itself perfectly.
///
/// So the second kind compares across files. The six fixture GGUFs are the same
/// 135M model quantised six ways by llama.cpp, so dequantising a tensor from
/// each and comparing against the fp16 build is a check against an external
/// implementation, on real weights, with no shared code. A layout error shows
/// up immediately as a correlation near zero.
@Suite("Block dequantisation")
struct BlockDequantiserTests {
    // MARK: - Known vectors

    private func decode(_ scheme: QuantisationScheme, _ bytes: [UInt8], count: Int) throws
        -> [Float]
    {
        let descriptor = try TensorDescriptor(
            name: "fixture", shape: TensorShape([count]), quantisation: scheme, dataOffset: 0)
        let view = try TensorView(descriptor: descriptor, bytes: Data(bytes))
        var output = MutableTensor(dataType: .float32, shape: try TensorShape([count]))
        try BlockDequantiser.dequantise(view, into: &output)
        return try output.toFloat32Array()
    }

    /// fp16 bit pattern, little-endian, as two bytes.
    private func half(_ value: Float) -> [UInt8] {
        let bits = Float16(value).bitPattern.littleEndian
        return [UInt8(truncatingIfNeeded: bits), UInt8(truncatingIfNeeded: bits >> 8)]
    }

    /// bf16 bit pattern, little-endian: the top two bytes of the fp32.
    private func brain(_ value: Float) -> [UInt8] {
        let bits = UInt16(truncatingIfNeeded: value.bitPattern >> 16).littleEndian
        return [UInt8(truncatingIfNeeded: bits), UInt8(truncatingIfNeeded: bits >> 8)]
    }

    /// Both format readers map bf16 — GGUF type 30 and safetensors `BF16` — and
    /// `ReferenceBackend` declares it supported, so a checkpoint holding it
    /// loaded and then threw at the first matmul rather than at load. bf16 is
    /// fp32 with the low mantissa truncated, so decoding it is a shift.
    @Test(arguments: [Float(0), 1, -1, 2.5, -0.125, 65536, -3.0517578e-5])
    func `bf16 widens by restoring the mantissa bits the format dropped`(
        value: Float
    ) throws {
        let expected = Float(bitPattern: value.bitPattern & 0xFFFF_0000)
        let values = try decode(.none(.bfloat16), brain(value), count: 1)
        #expect(values[0] == expected)
    }

    @Test func `Q4_0 splits nibbles across the block, low half first`() throws {
        // Scale 0.5, every nibble distinct: byte j holds low nibble j and high
        // nibble j. The low nibbles must land at outputs 0-15 and the high ones
        // at 16-31 — not interleaved, which is the mistake this pins.
        var bytes = half(0.5)
        for index in 0 ..< 16 { bytes.append(UInt8(index) | (UInt8(15 - index) << 4)) }
        let values = try decode(.q4_0, bytes, count: 32)

        for index in 0 ..< 16 {
            #expect(values[index] == Float(index - 8) * 0.5)
            #expect(values[16 + index] == Float((15 - index) - 8) * 0.5)
        }
    }

    @Test func `Q4_1 uses a learned offset instead of Q4_0's implicit -8`() throws {
        var bytes = half(0.25) + half(-1.0)
        for index in 0 ..< 16 { bytes.append(UInt8(index) | (UInt8(index) << 4)) }
        let values = try decode(.q4_1, bytes, count: 32)
        for index in 0 ..< 16 {
            #expect(abs(values[index] - (Float(index) * 0.25 - 1)) < 1e-5)
            #expect(abs(values[16 + index] - (Float(index) * 0.25 - 1)) < 1e-5)
        }
    }

    @Test func `Q5_0 takes the fifth bit from the plane, low half from bits 0-15`() throws {
        // Set every high bit for the low half and none for the high half, so a
        // reader that took the wrong sixteen bits produces the mirror image.
        var bytes = half(1.0)
        bytes.append(contentsOf: littleEndianBytes(UInt32(0x0000_FFFF)))
        for index in 0 ..< 16 { bytes.append(UInt8(index) | (UInt8(index) << 4)) }
        let values = try decode(.q5_0, bytes, count: 32)
        for index in 0 ..< 16 {
            #expect(values[index] == Float(index + 16 - 16))
            #expect(values[16 + index] == Float(index - 16))
        }
    }

    @Test func `Q5_1 is Q5_0 with an offset and no -16 bias`() throws {
        var bytes = half(2.0) + half(3.0)
        bytes.append(contentsOf: littleEndianBytes(UInt32(0xFFFF_0000)))
        for _ in 0 ..< 16 { bytes.append(UInt8(1) | (UInt8(2) << 4)) }
        let values = try decode(.q5_1, bytes, count: 32)
        for index in 0 ..< 16 {
            #expect(values[index] == 1 * 2 + 3)
            #expect(values[16 + index] == (2 + 16) * 2 + 3)
        }
    }

    @Test func `Q8_0 reads its quants as signed`() throws {
        // -128 read as unsigned would be +128, and the sign is the whole
        // content of an 8-bit quantisation.
        var bytes = half(0.125)
        for index in 0 ..< 32 { bytes.append(UInt8(bitPattern: Int8(index) &- 16)) }
        let values = try decode(.q8_0, bytes, count: 32)
        for index in 0 ..< 32 {
            #expect(values[index] == Float(index - 16) * 0.125)
        }
    }

    @Test func `Q4_K reconstructs d * scale * q - dmin * min, per 32-weight sub-block`() throws {
        // Scales 1..8 and minimums 0, so each sub-block decodes at a different
        // slope and a mis-mapped scale index is visible as a discontinuity.
        var bytes = half(1.0) + half(1.0)
        var scales = [UInt8](repeating: 0, count: 12)
        for pair in 0 ..< 4 {
            scales[pair] = UInt8(pair + 1)  // low four scales, plain 6-bit
            scales[pair + 4] = 0  // low four minimums
        }
        for pair in 0 ..< 4 {
            scales[pair + 8] = UInt8(pair + 5)  // high four scales, low nibble
        }
        bytes.append(contentsOf: scales)
        for _ in 0 ..< 128 { bytes.append(0x21) }  // low nibble 1, high nibble 2
        let values = try decode(.q4_K, bytes, count: 256)

        // The fixture packs scale i+1 at index i for all eight sub-blocks —
        // the first four plainly, the last four through the split encoding —
        // so the decoded slopes must run 1..8 in order. A mis-mapped split
        // index shows up as a repeated or skipped slope.
        for group in 0 ..< 4 {
            #expect(values[group * 64] == Float(group * 2 + 1) * 1)
            #expect(values[group * 64 + 32] == Float(group * 2 + 2) * 2)
        }
    }

    @Test func `Q6_K assembles six bits and applies a signed per-16 scale`() throws {
        // A negative scale is the point: `scales` is int8, and reading it as
        // unsigned flips the sign of a quarter of every tensor.
        var bytes = [UInt8](repeating: 0, count: 210)
        for index in 0 ..< 128 { bytes[index] = 0x10 }  // low nibble 0, high nibble 1
        for index in 0 ..< 64 { bytes[128 + index] = 0b0000_0001 }  // q1 gets +16
        for index in 0 ..< 16 { bytes[192 + index] = UInt8(bitPattern: Int8(-2)) }
        bytes[208 ... 209] = ArraySlice(half(0.5))
        let values = try decode(.q6_K, bytes, count: 256)

        // q1 = 0 | (1 << 4) = 16, minus the 32 bias = -16, times scale -2,
        // times d 0.5 => +16.
        #expect(values[0] == 16)
        // q3 = 1 | (0 << 4) = 1, minus 32 = -31, times -2 times 0.5 => +31.
        #expect(values[64] == 31)
    }

    @Test func `an unimplemented packing fails naming the type, not the file`() throws {
        let scheme = QuantisationScheme.opaque(
            name: "ggml_type 16 (IQ2_XXS)", blockElementCount: 256, blockByteCount: 66)
        #expect(throws: EngineError.unsupportedQuantisation("ggml_type 16 (IQ2_XXS)")) {
            _ = try decode(scheme, [UInt8](repeating: 0, count: 66), count: 256)
        }
    }

    @Test func `dequantising into the wrong-sized output is refused`() throws {
        let descriptor = try TensorDescriptor(
            name: "t", shape: TensorShape([32]), quantisation: .q8_0, dataOffset: 0)
        let view = try TensorView(descriptor: descriptor, bytes: Data(count: 34))
        var wrong = MutableTensor(dataType: .float32, shape: try TensorShape([16]))
        #expect(throws: EngineError.self) { try BlockDequantiser.dequantise(view, into: &wrong) }

        var wrongType = MutableTensor(dataType: .float16, shape: try TensorShape([32]))
        #expect(throws: EngineError.self) {
            try BlockDequantiser.dequantise(view, into: &wrongType)
        }
    }

    // MARK: - Against llama.cpp's own output

    @Test(arguments: ["Q4_0", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"])
    func `every packing decodes to the weights the fp16 build holds`(quantisation: String) throws {
        // The external check. llama.cpp quantised these files; nothing in this
        // package participated, so agreement is evidence about the layouts
        // rather than about self-consistency. A wrong layout does not land near
        // these budgets — it lands at or above 1.0, because the decoded weights
        // are then uncorrelated with the real ones.
        let reference = try GGUFFormat.load(
            at: try ModelFixtures.require(ModelFixtures.gguf("f16"), "download"))
        let quantised = try GGUFFormat.load(
            at: try ModelFixtures.require(ModelFixtures.gguf(quantisation), "download"))

        // Budgets are keyed by the packing each tensor actually has, not by the
        // file's name. A "Q4_K_M" build of this model is mostly Q5_0, because
        // its 576-wide rows are not a whole number of 256-weight super-blocks
        // and llama.cpp falls back per tensor. Judging by the label would test
        // the wrong thing.
        // Measured on these fixtures, then rounded up by about a third:
        // Q8_0 0.004, Q6_K 0.011, Q5_1 0.042, Q5_0 0.051, Q4_K 0.068,
        // Q4_0 0.087. The margin absorbs a different tensor's statistics, not
        // a different layout.
        let budgets: [QuantisationScheme: Double] = [
            .none(.float32): 1e-6, .none(.float16): 1e-6,
            .q8_0: 0.01, .q6_K: 0.02, .q5_K: 0.06, .q5_1: 0.06, .q5_0: 0.07,
            .q4_K: 0.10, .q4_1: 0.14, .q4_0: 0.14
        ]
        let names = [
            "token_embd.weight", "blk.0.attn_q.weight", "blk.0.ffn_down.weight",
            "blk.15.ffn_gate.weight", "blk.29.attn_v.weight", "output_norm.weight"
        ]
        for name in names {
            let scheme = try quantised.descriptor(of: name).quantisation
            let budget = try #require(budgets[scheme], "no budget stated for \(scheme)")
            let error = try relativeRMSError(
                try dequantised(reference, name), try dequantised(quantised, name))
            #expect(error < budget, "\(name) as \(scheme) decoded at relative RMS \(error)")
            // And not identical either: a tensor that came back exactly right
            // would mean the fixture is not the quantisation it claims to be.
            if scheme.isQuantised { #expect(error > 1e-4) }
        }
    }

    @Test func `the legacy 32-weight packings are what these files are mostly made of`() throws {
        // Not hypothetical, and not rare. Of this model's 272 tensors, the
        // "Q4_K_M" build stores 166 as Q5_0 and the "Q5_K_M" build stores 166
        // as Q5_1, because a 576-wide row is not a whole number of 256-weight
        // super-blocks. A loader implementing only the type on the label reads
        // 39% of its own file — which is exactly what the first run against
        // these fixtures found.
        let expected: [String: QuantisationScheme] = [
            "Q4_0": .q4_1, "Q4_K_M": .q5_0, "Q5_K_M": .q5_1
        ]
        for (build, scheme) in expected {
            let weights = try GGUFFormat.load(
                at: try ModelFixtures.require(ModelFixtures.gguf(build), "download"))
            #expect(
                weights.quantisations.contains(scheme),
                "\(build) was expected to mix in \(scheme)")
        }
    }

    /// Root-mean-square error relative to the reference's own magnitude, which
    /// is the only scale-free way to compare two quantisations of one tensor.
    private func relativeRMSError(_ reference: [Float], _ candidate: [Float]) throws -> Double {
        #expect(reference.count == candidate.count)
        var squaredError: Double = 0
        var squaredSignal: Double = 0
        for index in 0 ..< reference.count {
            let error = Double(reference[index] - candidate[index])
            squaredError += error * error
            squaredSignal += Double(reference[index]) * Double(reference[index])
        }
        guard squaredSignal > 0 else { return 0 }
        return (squaredError / squaredSignal).squareRoot()
    }

    @Test func `a row slice decodes to the same values as the rows of the whole tensor`() throws {
        // The mechanism a sparsely activated model reads its active subset
        // through: slicing must be an addressing change and nothing else.
        let weights = try GGUFFormat.load(
            at: try ModelFixtures.require(ModelFixtures.gguf("Q6_K"), "download"))
        let view = try weights.view(of: "blk.0.ffn_gate.weight")
        let rowLength = view.shape.leadingDimension

        var whole = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &whole)
        let all = try whole.toFloat32Array()

        let slice = try view.rows(3 ..< 7)
        var part = MutableTensor(dataType: .float32, shape: slice.shape)
        try BlockDequantiser.dequantise(slice, into: &part)
        let some = try part.toFloat32Array()

        #expect(some.count == 4 * rowLength)
        #expect(Array(all[(3 * rowLength) ..< (7 * rowLength)]) == some)
    }

    @Test func `a row slice outside the tensor is refused`() throws {
        let weights = try GGUFFormat.load(
            at: try ModelFixtures.require(ModelFixtures.gguf("Q6_K"), "download"))
        let view = try weights.view(of: "blk.0.ffn_gate.weight")
        #expect(throws: EngineError.self) { try view.rows(0 ..< 100_000) }
        #expect(throws: EngineError.self) { try view.rows(-1 ..< 2) }
    }

    private func dequantised(_ weights: ModelWeights, _ name: String) throws -> [Float] {
        let view = try weights.view(of: name)
        var output = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &output)
        return try output.toFloat32Array()
    }
}
