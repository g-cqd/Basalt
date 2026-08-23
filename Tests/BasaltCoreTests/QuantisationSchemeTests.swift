import Testing

@testable import BasaltCore

@Suite("QuantisationScheme")
struct QuantisationSchemeTests {
    @Test(
        "each GGUF block type reports the layout llama.cpp actually writes",
        arguments: [
            (QuantisationScheme.q4_0, 32, 18),
            (.q8_0, 32, 34),
            (.q4_K, 256, 144),
            (.q5_K, 256, 176),
            (.q6_K, 256, 210),
        ])
    func ggufBlockLayouts(scheme: QuantisationScheme, elements: Int, bytes: Int) {
        #expect(scheme.blockElementCount == elements)
        #expect(scheme.blockByteCount == bytes)
    }

    @Test func `bits per weight follows from the block layout, not from the name`() {
        // Q4_0 is 4.5 bpw, not 4: the fp16 scale costs half a bit per weight.
        #expect(abs(QuantisationScheme.q4_0.bitsPerWeight - 4.5) < 1e-9)
        #expect(abs(QuantisationScheme.q8_0.bitsPerWeight - 8.5) < 1e-9)
        #expect(abs(QuantisationScheme.q4_K.bitsPerWeight - 4.5) < 1e-9)
        #expect(abs(QuantisationScheme.q5_K.bitsPerWeight - 5.5) < 1e-9)
        #expect(abs(QuantisationScheme.q6_K.bitsPerWeight - 6.5625) < 1e-9)
    }

    @Test func `MLX 4-bit at group 64 is exactly 4.5 bpw, matching GGUF Q4_0`() {
        // MLX stores one fp16 scale and one fp16 bias per group, so a group of
        // 64 costs 4 extra bytes: 4 + 32/64 = 4.5 bpw exactly. Unlike ggml it
        // keeps those 4 bytes in *sibling tensors*, so the block itself is the
        // 32 packed bytes and the rest is counted separately — the tensor's own
        // length must exclude them or the file will not validate, and the
        // roofline must include them or decode is priced 11% cheap.
        let mlx4 = QuantisationScheme.mlxAffine(bits: 4, groupSize: 64)
        #expect(abs(mlx4.bitsPerWeight - 4.5) < 1e-9)
        #expect(mlx4.blockElementCount == 64)
        #expect(mlx4.blockByteCount == 32)
        #expect(mlx4.auxiliaryBytesPerBlock == 4)
        #expect(QuantisationScheme.q4_0.auxiliaryBytesPerBlock == 0)

        let mlx4g32 = QuantisationScheme.mlxAffine(bits: 4, groupSize: 32)
        #expect(abs(mlx4g32.bitsPerWeight - 5.0) < 1e-9)
        let mlx8 = QuantisationScheme.mlxAffine(bits: 8, groupSize: 64)
        #expect(abs(mlx8.bitsPerWeight - 8.5) < 1e-9)
    }

    @Test func `an unquantised scheme reports its element type's width and no blocking`() {
        #expect(QuantisationScheme.none(.float16).blockElementCount == 1)
        #expect(QuantisationScheme.none(.float16).blockByteCount == 2)
        #expect(QuantisationScheme.none(.float32).bitsPerWeight == 32)
    }

    @Test func `byte counts round up only on whole blocks, because tensors are block-aligned`() throws {
        #expect(try QuantisationScheme.q4_K.byteCount(forElements: 256) == 144)
        #expect(try QuantisationScheme.q4_K.byteCount(forElements: 2048) == 1152)
        #expect(try QuantisationScheme.none(.float32).byteCount(forElements: 7) == 28)
    }

    @Test func `a tensor whose element count is not a whole number of blocks is rejected`() {
        #expect(throws: EngineError.self) { try QuantisationScheme.q4_K.byteCount(forElements: 100) }
        #expect(throws: EngineError.self) { try QuantisationScheme.q4_0.byteCount(forElements: 33) }
    }

    @Test func `schemes are Codable so a calibration file can name them`() throws {
        let schemes: [QuantisationScheme] = [
            .none(.float16), .q4_0, .q4_K, .q5_K, .q6_K, .q8_0, .mlxAffine(bits: 4, groupSize: 64),
        ]
        let data = try JSONEncoder().encode(schemes)
        #expect(try JSONDecoder().decode([QuantisationScheme].self, from: data) == schemes)
    }
}

import struct Foundation.Data
import class Foundation.JSONDecoder
import class Foundation.JSONEncoder
