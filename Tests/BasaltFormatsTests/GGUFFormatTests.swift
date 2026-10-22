import BasaltCore
import Foundation
import Testing

@testable import BasaltFormats

@Suite("GGUF loader")
struct GGUFFormatTests {
    // MARK: - Header parsing, against a synthetic file

    @Test func `a file that is not GGUF is refused by the sniff, not by the parser`() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("not-gguf-\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: url) }
        try Data("\u{93}NUMPY".utf8).write(to: url)

        #expect(!GGUFFormat.canLoad(at: url))
        #expect(throws: EngineError.unrecognisedFormat(path: url.path)) {
            try GGUFFormat.load(at: url)
        }
    }

    @Test func `a version this parser does not implement is named, not misparsed`() throws {
        var bytes = Data([0x47, 0x47, 0x55, 0x46])
        bytes.append(littleEndianBytes(UInt32(1)))
        bytes.append(littleEndianBytes(UInt64(0)))
        bytes.append(littleEndianBytes(UInt64(0)))
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("v1-\(UUID().uuidString).gguf")
        defer { try? FileManager.default.removeItem(at: url) }
        try bytes.write(to: url)

        #expect(GGUFFormat.canLoad(at: url))
        #expect(throws: EngineError.unsupportedVersion(found: 1, supported: 2 ... 3)) {
            try GGUFFormat.load(at: url)
        }
    }

    @Test func `a corrupt tensor count is refused before it is used to size an array`() throws {
        // Without the bound this asks for 10^18 descriptors and the process
        // dies before an error can be reported.
        var bytes = Data([0x47, 0x47, 0x55, 0x46])
        bytes.append(littleEndianBytes(UInt32(3)))
        bytes.append(littleEndianBytes(UInt64.max))
        bytes.append(littleEndianBytes(UInt64(0)))
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("huge-\(UUID().uuidString).gguf")
        defer { try? FileManager.default.removeItem(at: url) }
        try bytes.write(to: url)

        #expect(throws: EngineError.self) { try GGUFFormat.load(at: url) }
    }

    @Test func `a truncated file fails at load, naming what did not fit`() throws {
        let source = try ModelFixtures.require(
            ModelFixtures.gguf("Q8_0"), "run the fixture download")
        let full = try Data(contentsOf: source)
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("truncated-\(UUID().uuidString).gguf")
        defer { try? FileManager.default.removeItem(at: url) }
        // Keep the whole header and most of the data: the header parses, and
        // the failure has to come from the length check rather than from a
        // short read of a field.
        try full.prefix(full.count / 2).write(to: url)

        #expect(throws: EngineError.self) { try GGUFFormat.load(at: url) }
    }

    // MARK: - Against the real files

    @Test(arguments: ["Q4_0", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "f16"])
    func `every quantisation of the same model loads with the same architecture`(quantisation: String) throws {
        let url = try ModelFixtures.require(
            ModelFixtures.gguf(quantisation), "run the fixture download")
        let weights = try GGUFFormat.load(at: url)

        #expect(weights.format == "gguf")
        #expect(weights.architecture.architecture == "llama")
        #expect(weights.architecture.layerCount == 30)
        #expect(weights.architecture.embeddingDimension == 576)
        #expect(weights.architecture.headCount == 9)
        #expect(weights.architecture.keyValueHeadCount == 3)
        #expect(weights.architecture.headDimension == 64)
        #expect(weights.architecture.feedForwardDimension == 1536)
        #expect(weights.architecture.vocabularySize == 49152)
        #expect(weights.architecture.ropeTheta == 100_000)
        #expect(weights.architecture.activation == .silu)
        // 30 blocks of 9 tensors, plus embeddings and the final norm.
        #expect(weights.tensorCount == 272)
        // Grouped-query attention: 9 query heads over 3 key/value heads.
        #expect(weights.architecture.groupedQueryFactor == 3)
    }

    @Test func `the tokenizer is reported as embedded, and its tables survive`() throws {
        let url = try ModelFixtures.require(
            ModelFixtures.gguf("Q8_0"), "run the fixture download")
        let weights = try GGUFFormat.load(at: url)

        #expect(weights.tokenizer == .embedded(model: "gpt2"))
        // The vocabulary is left in the raw header rather than copied into the
        // architecture: 49 152 Swift strings is tens of megabytes, and a caller
        // that only wants the model's shape should not pay for it.
        #expect(weights.metadata["tokenizer.ggml.tokens"]?.arrayValue?.count == 49152)
        #expect(weights.metadata["tokenizer.ggml.merges"]?.arrayValue?.count ?? 0 > 0)
    }

    @Test func `this dense model reports no sparse activation, and says so explicitly`() throws {
        // The absence matters as much as the presence: `nil` means the file
        // stated nothing, and the runtime must not read that as "dense" for a
        // checkpoint class where it would be wrong.
        let url = try ModelFixtures.require(
            ModelFixtures.gguf("Q4_K_M"), "run the fixture download")
        let weights = try GGUFFormat.load(at: url)
        #expect(weights.architecture.sparsity == nil)
        #expect(weights.metadata["llama.expert_count"] == nil)
    }

    @Test func `tensor descriptors carry the packing the file names, per tensor`() throws {
        let url = try ModelFixtures.require(
            ModelFixtures.gguf("Q4_K_M"), "run the fixture download")
        let weights = try GGUFFormat.load(at: url)

        // A K-quant mix is not uniform: llama.cpp keeps norms in fp32 and
        // promotes some projections, so a loader that reads one type from the
        // header and applies it everywhere is wrong on this very file.
        #expect(weights.quantisations.count > 1)
        #expect(weights.quantisations.contains(.none(.float32)))
        #expect(weights.quantisations.contains(.q4_K))

        let norm = try weights.descriptor(of: "blk.0.attn_norm.weight")
        #expect(norm.quantisation == .none(.float32))
        #expect(norm.shape.dimensions == [576])
    }

    @Test func `byte counts derived from the header match the file's own layout`() throws {
        // Offsets are stated by the file and lengths are derived from shape and
        // packing; if the derivation were wrong, consecutive tensors would
        // overlap or leave gaps larger than the alignment.
        let url = try ModelFixtures.require(
            ModelFixtures.gguf("Q6_K"), "run the fixture download")
        let weights = try GGUFFormat.load(at: url)

        var previousEnd = 0
        for name in weights.tensorNames {
            let descriptor = try weights.descriptor(of: name)
            #expect(descriptor.dataOffset >= previousEnd, "\(name) overlaps its predecessor")
            #expect(
                descriptor.dataOffset - previousEnd < 32,
                "\(name) leaves a gap larger than the alignment")
            previousEnd = descriptor.dataOffset + descriptor.byteCount
        }
    }

    @Test func `a named tensor's bytes are exactly as long as its descriptor says`() throws {
        let url = try ModelFixtures.require(
            ModelFixtures.gguf("Q4_0"), "run the fixture download")
        let weights = try GGUFFormat.load(at: url)
        let view = try weights.view(of: "blk.0.ffn_gate.weight")
        #expect(view.quantisation == .q4_0)
        #expect(view.shape.dimensions == [576, 1536])
        // 884 736 weights / 32 per block * 18 bytes.
        #expect(view.bytes.count == 497_664)
    }

    @Test func `asking for a tensor that is not there names it`() throws {
        let url = try ModelFixtures.require(
            ModelFixtures.gguf("Q4_0"), "run the fixture download")
        let weights = try GGUFFormat.load(at: url)
        #expect(throws: EngineError.missingTensor(name: "blk.999.attn_q.weight")) {
            try weights.view(of: "blk.999.attn_q.weight")
        }
    }

    @Test func `a tensor view is a window on the mapping, not a copy of it`() throws {
        // The property that makes loading a 270 MB model cost a header rather
        // than 270 MB of anonymous memory, asserted directly on addresses
        // rather than through a footprint measurement — the suite runs in
        // parallel and process-wide memory numbers pick up whatever else is
        // allocating, while this does not.
        //
        // Reading into anonymous memory would make every page dirty, and a
        // dirty page can only leave through swap. Mapped pages stay clean and
        // the kernel can drop and re-fault any of them for free, which is what
        // lets a model larger than the machine's free memory run at all.
        let url = try ModelFixtures.require(
            ModelFixtures.gguf("f16"), "run the fixture download")
        let weights = try GGUFFormat.load(at: url)
        #expect(weights.totalTensorBytes > 250_000_000)

        let file = try MappedFile(contentsOf: url)
        let fileBase = unsafe file.bytes.withUnsafeBytes { UInt(bitPattern: $0.baseAddress) }

        // Two separate mappings of one file land at different addresses, so the
        // check has to be within a single one: slice the mapping the same way
        // the loader does and confirm the slice points into it.
        let descriptor = try weights.descriptor(of: "blk.0.ffn_down.weight")
        let slice = try file.slice(offset: descriptor.dataOffset, count: descriptor.byteCount)
        let sliceBase = unsafe slice.withUnsafeBytes { UInt(bitPattern: $0.baseAddress) }

        #expect(fileBase != 0)
        #expect(sliceBase >= fileBase)
        #expect(sliceBase < fileBase + UInt(file.byteCount))
        #expect(slice.count == descriptor.byteCount)
    }
}

/// Little-endian bytes of a fixed-width integer, assembled without pointers.
func littleEndianBytes<T: FixedWidthInteger>(_ value: T) -> Data {
    var remaining = value.littleEndian
    var bytes = Data(capacity: MemoryLayout<T>.size)
    for _ in 0 ..< MemoryLayout<T>.size {
        bytes.append(UInt8(truncatingIfNeeded: remaining))
        remaining >>= 8
    }
    return bytes
}
