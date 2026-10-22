import BasaltCore
import Foundation
import Testing

@testable import BasaltFormats

@Suite("MLX loader")
struct MLXFormatTests {
    // MARK: - Against a real MLX export

    @Test func `a 4-bit MLX export loads with the architecture its config states`() throws {
        let directory = try #require(ModelFixtures.mlxDirectory, "no MLX model in the HF cache")
        #expect(MLXFormat.canLoad(at: directory))

        let sut = try MLXFormat.load(at: directory)
        #expect(sut.format == "mlx")
        #expect(sut.architecture.architecture == "llama")
        #expect(sut.architecture.layerCount == 28)
        #expect(sut.architecture.embeddingDimension == 3072)
        #expect(sut.architecture.feedForwardDimension == 8192)
        #expect(sut.architecture.headCount == 24)
        #expect(sut.architecture.keyValueHeadCount == 8)
        #expect(sut.architecture.headDimension == 128)
        #expect(sut.architecture.vocabularySize == 128_256)
        #expect(sut.architecture.ropeTheta == 500_000)
        #expect(sut.architecture.normEpsilon == 1e-5)
        #expect(sut.architecture.tiesWordEmbeddings)
        #expect(sut.architecture.groupedQueryFactor == 3)
    }

    @Test func `MLX rotates the halves where GGUF interleaves the pairs`() throws {
        // Invisible in every shape and audible in the output: a model loaded
        // with the wrong pairing is fluent and ignores word order. It is
        // carried per format rather than inferred because neither file says.
        let directory = try #require(ModelFixtures.mlxDirectory, "no MLX model in the HF cache")
        let sut = try MLXFormat.load(at: directory)
        #expect(sut.architecture.ropePairing == .halved)

        let gguf = try GGUFFormat.load(
            at: try ModelFixtures.require(ModelFixtures.gguf("Q8_0"), "download"))
        #expect(gguf.architecture.ropePairing == .interleaved)
    }

    @Test func `4-bit at group 64 is exactly 4.5 bits per weight, as GGUF Q4_0 is`() throws {
        // The number that matters. Decode sits at 96-104% of the memory roof,
        // so bits per weight is very nearly the token rate, and two formats
        // arriving at 4.5 by completely different routes are interchangeable
        // for that purpose. MLX gets there with four bits plus one fp16 scale
        // and one fp16 bias per 64 weights; GGUF's Q4_0 with four bits plus one
        // fp16 scale per 32.
        let directory = try #require(ModelFixtures.mlxDirectory, "no MLX model in the HF cache")
        let sut = try MLXFormat.load(at: directory)
        let descriptor = try sut.descriptor(of: "model.layers.0.mlp.down_proj.weight")
        let scheme = descriptor.quantisation
        #expect(scheme == .mlxAffine(bits: 4, groupSize: 64))
        #expect(abs(scheme.bitsPerWeight - 4.5) < 1e-9)
        #expect(abs(QuantisationScheme.q4_0.bitsPerWeight - 4.5) < 1e-9)
    }

    @Test func `a packed U32 tensor reports its shape in weights, not in words`() throws {
        // The file states [3072, 1024] outermost-first because eight 4-bit
        // weights share a uint32. The runtime needs 8192 in-features and
        // innermost-first, and the conversion happens here so no kernel has to
        // know that MLX packs.
        let directory = try #require(ModelFixtures.mlxDirectory, "no MLX model in the HF cache")
        let sut = try MLXFormat.load(at: directory)
        let descriptor = try sut.descriptor(of: "model.layers.0.mlp.down_proj.weight")
        #expect(descriptor.shape.dimensions == [8192, 3072])
        #expect(descriptor.elementCount == 8192 * 3072)
        // 25 165 824 weights at four bits is 12 582 912 packed bytes.
        #expect(descriptor.byteCount == 12_582_912)
    }

    @Test func `scale and bias planes are attached to their weight, not listed beside it`() throws {
        // Surfacing them as tensors would let a caller apply a scale twice, and
        // would make the tensor count disagree with the model's parameter count.
        let directory = try #require(ModelFixtures.mlxDirectory, "no MLX model in the HF cache")
        let sut = try MLXFormat.load(at: directory)
        #expect(!sut.contains("model.layers.0.mlp.down_proj.scales"))
        #expect(!sut.contains("model.layers.0.mlp.down_proj.biases"))

        let view = try sut.view(of: "model.layers.0.mlp.down_proj.weight")
        // 25 165 824 weights / 64 per group * 2 bytes per fp16.
        #expect(view.scales?.count == 786_432)
        #expect(view.biases?.count == 786_432)
    }

    @Test func `an unquantised tensor keeps its own dtype and has no planes`() throws {
        let directory = try #require(ModelFixtures.mlxDirectory, "no MLX model in the HF cache")
        let sut = try MLXFormat.load(at: directory)
        let norm = try sut.descriptor(of: "model.layers.0.input_layernorm.weight")
        #expect(norm.quantisation == .none(.float16))
        #expect(norm.shape.dimensions == [3072])
        let normView = try sut.view(of: "model.layers.0.input_layernorm.weight")
        #expect(normView.scales == nil)
    }

    @Test func `decoded weights are finite and spread, not a constant or a NaN field`() throws {
        // A wrong bit offset in the packing decodes to a small set of repeated
        // values; a wrong plane offset decodes to NaN or to zero. Both are
        // caught by looking at the distribution, which is the only external
        // check available without an MLX runtime to compare against.
        let directory = try #require(ModelFixtures.mlxDirectory, "no MLX model in the HF cache")
        let sut = try MLXFormat.load(at: directory)
        let view = try sut.view(of: "model.layers.0.self_attn.q_proj.weight").rows(0 ..< 8)

        var output = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &output)
        let values = try output.toFloat32Array()

        #expect(values.allSatisfy { $0.isFinite })
        let mean = values.reduce(0, +) / Float(values.count)
        let variance =
            values.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(values.count)
        // A trained projection has a small, non-zero spread. Zero variance
        // means every weight decoded the same, which is what a bad bit offset
        // produces.
        #expect(variance > 1e-9)
        #expect(variance < 1)
        #expect(abs(mean) < 0.1)
        #expect(Set(values.prefix(64)).count > 8)
    }

    @Test func `a row slice of a packed tensor decodes to the same values`() throws {
        // The path a sparsely activated model reads its active subset through,
        // on the packing where it is hardest: the scale planes have to slice by
        // the same rows as the weights.
        let directory = try #require(ModelFixtures.mlxDirectory, "no MLX model in the HF cache")
        let sut = try MLXFormat.load(at: directory)
        let view = try sut.view(of: "model.layers.0.self_attn.k_proj.weight").rows(0 ..< 16)

        var whole = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &whole)
        let all = try whole.toFloat32Array()

        let slice = try view.rows(4 ..< 9)
        var part = MutableTensor(dataType: .float32, shape: slice.shape)
        try BlockDequantiser.dequantise(slice, into: &part)
        let some = try part.toFloat32Array()

        let rowLength = view.shape.leadingDimension
        #expect(some.count == 5 * rowLength)
        #expect(Array(all[(4 * rowLength) ..< (9 * rowLength)]) == some)
    }

    @Test func `a dense checkpoint reports no routing, and says so as absence`() throws {
        let directory = try #require(ModelFixtures.mlxDirectory, "no MLX model in the HF cache")
        let sut = try MLXFormat.load(at: directory)
        #expect(sut.architecture.sparsity == nil)
    }

    @Test func `keys the engine does not model survive on the raw metadata`() throws {
        // `rope_scaling` describes Llama 3's frequency stretching, which this
        // phase does not implement. Dropping it at the boundary would make the
        // layer that does implement it reopen the file.
        let directory = try #require(ModelFixtures.mlxDirectory, "no MLX model in the HF cache")
        let sut = try MLXFormat.load(at: directory)
        #expect(sut.metadata["rope_scaling"] != nil)
        #expect(sut.metadata["quantization"] != nil)
        let tokenizerPath = directory.appendingPathComponent("tokenizer.json").path
        #expect(sut.tokenizer == .sidecarFile(path: tokenizerPath))
    }

    // MARK: - Malformed input

    @Test func `a directory without a config is not an MLX model`() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("mlx-empty-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        #expect(!MLXFormat.canLoad(at: directory))
        #expect(throws: EngineError.self) { try MLXFormat.load(at: directory) }
    }

    @Test func `a header length larger than the file is refused before it allocates`() throws {
        var bytes = littleEndianBytes(UInt64.max)
        bytes.append(Data("{}".utf8))
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("bad-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try bytes.write(to: url)

        #expect(!SafetensorsFile.looksLikeSafetensors(at: url))
        #expect(throws: EngineError.self) { try SafetensorsFile(contentsOf: url) }
    }

    @Test func `an entry whose range runs past the file is refused`() throws {
        let header = #"{"t":{"dtype":"F32","shape":[4],"data_offsets":[0,1000000]}}"#
        let url = try writeSafetensors(header: header, dataBytes: 16)
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: EngineError.self) { try SafetensorsFile(contentsOf: url) }
    }

    @Test func `an entry whose range runs backwards is refused`() throws {
        // `end < start` would produce a negative length and then an
        // out-of-range slice of the mapping.
        let header = #"{"t":{"dtype":"F32","shape":[4],"data_offsets":[16,0]}}"#
        let url = try writeSafetensors(header: header, dataBytes: 32)
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: EngineError.self) { try SafetensorsFile(contentsOf: url) }
    }

    @Test func `a negative extent is refused`() throws {
        let header = #"{"t":{"dtype":"F32","shape":[-4],"data_offsets":[0,16]}}"#
        let url = try writeSafetensors(header: header, dataBytes: 32)
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: EngineError.invalidShape(dimensions: [-4])) {
            try SafetensorsFile(contentsOf: url)
        }
    }

    @Test func `an entry missing a required field is refused, naming the tensor`() throws {
        let header = #"{"t":{"dtype":"F32","shape":[4]}}"#
        let url = try writeSafetensors(header: header, dataBytes: 32)
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: EngineError.malformedField("safetensors entry t is malformed")) {
            try SafetensorsFile(contentsOf: url)
        }
    }

    @Test func `a range ending exactly at the last byte is accepted`() throws {
        // The off-by-one on the other side of the bound the previous tests
        // pin: `end == byteCount` is legal and must not be rejected.
        let header = #"{"t":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#
        let url = try writeSafetensors(header: header, dataBytes: 16)
        defer { try? FileManager.default.removeItem(at: url) }
        let sut = try SafetensorsFile(contentsOf: url)
        #expect(sut.entries.count == 1)
        #expect(sut.entries[0].byteCount == 16)
    }

    @Test func `a header that is not JSON is refused`() throws {
        let url = try writeSafetensors(header: "{not json", dataBytes: 8)
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: EngineError.self) { try SafetensorsFile(contentsOf: url) }
    }

    /// Builds a minimal safetensors file with the given header text.
    private func writeSafetensors(header: String, dataBytes: Int) throws -> URL {
        // Padded to an even header length with a trailing space, exactly as the
        // reference writers pad theirs: the loader refuses an odd data start —
        // the GPU reads fp16 tensors as typed halves — and these fixtures are
        // about *other* refusals, which the guard would otherwise shadow.
        var headerData = Data(header.utf8)
        if (8 + headerData.count) % 2 != 0 { headerData.append(UInt8(ascii: " ")) }
        var bytes = littleEndianBytes(UInt64(headerData.count))
        bytes.append(headerData)
        bytes.append(Data(count: dataBytes))
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("fixture-\(UUID().uuidString).safetensors")
        try bytes.write(to: url)
        return url
    }
}
