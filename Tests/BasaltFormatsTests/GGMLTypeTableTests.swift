import BasaltCore
import Testing

import struct Foundation.Data

@testable import BasaltFormats

/// The `ggml_type` table, checked entry by entry against the sizes `ggml.h`
/// states.
///
/// **Why every entry and not a sample.** A tag's block geometry is what the
/// loader multiplies a tensor's element count by to get its length, and that
/// length is what every offset in the file is validated against. A number that
/// is too large makes a well-formed file look truncated; a number that is too
/// small makes consecutive tensors overlap, so each one decodes from bytes
/// belonging to its neighbour — plausible values, wrong weights, no error
/// anywhere. `QuantisationSchemeTests` pins five of the sixteen packings this
/// build reads. The other eleven are pinned here, because "the five somebody
/// happened to write down" is the same coverage shape that left an activation
/// table wrong for six families.
///
/// The right-hand column is transcribed from `ggml.h`'s block structs at
/// llama.cpp `c060ca9`, independently of the sums spelled out in
/// ``QuantisationScheme/blockByteCount`` — the point of a second expression is
/// that an arithmetic slip in the first one has somewhere to fail.
@Suite("ggml type table")
struct GGMLTypeTableTests {
    /// `(tag, name, elements per block, bytes per block)` for every type this
    /// build decodes.
    static let decodable: [(tag: UInt32, scheme: QuantisationScheme, elements: Int, bytes: Int)] =
        [
            (0, .none(.float32), 1, 4),
            (1, .none(.float16), 1, 2),
            (2, .q4_0, 32, 18),
            (3, .q4_1, 32, 20),
            (6, .q5_0, 32, 22),
            (7, .q5_1, 32, 24),
            (8, .q8_0, 32, 34),
            (10, .q2_K, 256, 84),
            (11, .q3_K, 256, 110),
            (12, .q4_K, 256, 144),
            (13, .q5_K, 256, 176),
            (14, .q6_K, 256, 210),
            (18, .iq3_XXS, 256, 98),
            (20, .iq4_NL, 32, 18),
            (21, .iq3_S, 256, 110),
            (22, .iq2_S, 256, 82),
            (23, .iq4_XS, 256, 136),
            (30, .none(.bfloat16), 1, 2)
        ]

    /// `(tag, elements, bytes)` for every type this build can *measure* but not
    /// decode, which is what keeps a file with one exotic tensor loadable.
    static let sizedOnly: [(tag: UInt32, elements: Int, bytes: Int)] = [
        (9, 32, 36),  // Q8_1
        (15, 256, 292),  // Q8_K
        (16, 256, 66),  // IQ2_XXS
        (17, 256, 74),  // IQ2_XS
        (19, 256, 50),  // IQ1_S
        (24, 1, 1),  // I8
        (25, 1, 2),  // I16
        (26, 1, 4),  // I32
        (27, 1, 8),  // I64
        (28, 1, 8),  // F64
        (29, 256, 56)  // IQ1_M
    ]

    // MARK: - The decodable half

    @Test(arguments: decodable)
    func `each decodable tag maps to its packing at the size ggml writes`(
        tag: UInt32, scheme: QuantisationScheme, elements: Int, bytes: Int
    ) throws {
        let type = GGMLType(raw: tag)
        #expect(type.rawTag == tag, "tag \(tag) does not report itself")
        let quantisation = try type.quantisation()
        #expect(quantisation == scheme, "tag \(tag) is \(quantisation), not \(scheme)")
        #expect(quantisation.blockElementCount == elements)
        #expect(quantisation.blockByteCount == bytes)
    }

    @Test(arguments: decodable)
    func `a whole number of blocks sizes exactly, and one weight more does not`(
        tag: UInt32, scheme: QuantisationScheme, elements: Int, bytes: Int
    ) throws {
        // The arithmetic every offset in a GGUF file is checked against. Three
        // blocks rather than one, so a size expression that ignores its
        // multiplier is caught.
        #expect(try scheme.byteCount(forElements: elements * 3) == bytes * 3)
        guard elements > 1 else { return }
        #expect(
            throws: EngineError.misalignedTensor(
                elements: elements * 3 + 1, blockSize: elements)
        ) {
            _ = try scheme.byteCount(forElements: elements * 3 + 1)
        }
    }

    // MARK: - The sized-but-undecoded half

    @Test(arguments: sizedOnly)
    func `each sized tag keeps a file loadable and fails only when asked to decode`(
        tag: UInt32, elements: Int, bytes: Int
    ) throws {
        // Having the sizes is what lets a 272-tensor model with one exotic
        // tensor load at all: offsets stay verifiable, every other tensor stays
        // readable, and the failure moves to whoever asks for *that* tensor's
        // values. A tag that threw here instead would make one unusual weight
        // cost the whole checkpoint.
        let type = GGMLType(raw: tag)
        #expect(type.rawTag == tag)
        let quantisation = try type.quantisation()
        guard case .opaque(let name, let opaqueElements, let opaqueBytes) = quantisation else {
            Issue.record("tag \(tag) is \(quantisation), not opaque")
            return
        }
        #expect(opaqueElements == elements)
        #expect(opaqueBytes == bytes)
        #expect(name.contains("ggml_type \(tag)"), "\(name) does not name its tag")
        #expect(try quantisation.byteCount(forElements: elements * 2) == bytes * 2)
    }

    @Test(arguments: sizedOnly)
    func `asking a sized tag for its weights fails naming the type`(
        tag: UInt32, elements: Int, bytes: Int
    ) throws {
        // The other half of the bargain: the file loads, and the moment a caller
        // wants the values it is told which packing is missing rather than
        // getting zeroes.
        let scheme = try GGMLType(raw: tag).quantisation()
        let descriptor = try TensorDescriptor(
            name: "exotic", shape: TensorShape([elements]), quantisation: scheme, dataOffset: 0)
        let view = try TensorView(
            descriptor: descriptor, bytes: Data(repeating: 0, count: bytes))
        var output = MutableTensor(dataType: .float32, shape: try TensorShape([elements]))
        do {
            try BlockDequantiser.dequantise(view, into: &output)
            Issue.record("tag \(tag) decoded rather than refusing")
        } catch {
            guard case .unsupportedQuantisation(let named) = error else {
                Issue.record("tag \(tag) refused as \(error), not by packing")
                return
            }
            #expect(named.contains("ggml_type \(tag)"))
        }
    }

    // MARK: - The table as a whole

    @Test func `the two halves of the table name no tag twice`() {
        // A tag added to the sized list that is already decoded would be
        // shadowed — the decodable branch is tested first — so the entry would
        // sit there stating a size nobody reads, and a later reader would trust
        // it.
        let decodableTags = Set(Self.decodable.map(\.tag))
        let sizedTags = Set(Self.sizedOnly.map(\.tag))
        #expect(decodableTags.isDisjoint(with: sizedTags))
        #expect(decodableTags.count == 18)
        #expect(sizedTags.count == 11)
    }

    @Test func `every tag ggml has ever defined is either decoded, sized or named unknown`()
        throws
    {
        // The sweep. `ggml_type` runs to about forty today, and a tag outside
        // both tables must reach ``GGMLType/unknown(_:)`` and refuse *by
        // number* — the one answer that is honest, because without a block size
        // the file's own offsets cannot be checked and nothing after that tensor
        // can be trusted.
        let known = Set(Self.decodable.map(\.tag)).union(Self.sizedOnly.map(\.tag))
        for tag in UInt32(0) ... 64 {
            let type = GGMLType(raw: tag)
            #expect(type.rawTag == tag, "tag \(tag) does not report itself")
            if known.contains(tag) {
                #expect(throws: Never.self) { _ = try type.quantisation() }
                continue
            }
            guard case .unknown(let raw) = type else {
                Issue.record("tag \(tag) is \(type), which no table states")
                continue
            }
            #expect(raw == tag)
            #expect(
                throws: EngineError.unsupportedQuantisation(
                    "ggml_type \(tag) has no known block size")
            ) {
                _ = try type.quantisation()
            }
        }
    }

    @Test(arguments: [UInt32(65), 100, 1 << 16, 1 << 24, .max])
    func `a tag far outside the enum is unknown rather than wrapped`(tag: UInt32) {
        // The descriptor reads this field as a raw `UInt32` straight from the
        // file, so any of the four billion values is reachable from a corrupt
        // download.
        guard case .unknown(let raw) = GGMLType(raw: tag) else {
            Issue.record("tag \(tag) resolved to something")
            return
        }
        #expect(raw == tag)
        #expect(GGMLType(raw: tag).rawTag == tag)
    }

    @Test func `a tensor of an unknown type is refused at load, not at first use`() throws {
        // The line between "sized" and "unknown", drawn where it matters: an
        // unknown type has no block size, so the loader cannot check that
        // tensor's length against the file — and every later tensor's offset is
        // then unverifiable too. That is a refusal at load rather than a
        // deferred one.
        var writer = GGUFHeaderWriter.minimalLlama()
        writer.descriptors[0].type = 99
        let outcome = try GGUFHeaderWriter.withTemporaryFile(writer.data()) { url -> EngineError? in
            do {
                _ = try GGUFFormat.load(at: url)
                return nil
            } catch let error as EngineError {
                return error
            }
        }
        guard case .unsupportedQuantisation(let named) = try #require(outcome) else {
            Issue.record("an unknown ggml type loaded")
            return
        }
        #expect(named.contains("99"))
    }

    @Test func `a tensor of a sized-but-undecoded type loads with the rest of the file`() throws {
        // The behaviour the sized table exists for, end to end: a checkpoint
        // carrying one `IQ2_XXS` tensor must still yield an architecture and
        // every other tensor.
        var writer = GGUFHeaderWriter.minimalLlama()
        writer.descriptors[0] = GGUFHeaderWriter.Descriptor(
            name: "token_embd.weight", dimensions: [256, 2], type: 16, offset: 0,
            byteCount: 2 * 66)
        let weights = try GGUFHeaderWriter.withTemporaryFile(writer.data()) { url in
            try GGUFFormat.load(at: url)
        }
        #expect(weights.architecture.layerCount == 2)
        let descriptor = try weights.descriptor(of: "token_embd.weight")
        #expect(descriptor.byteCount == 132)
    }
}
