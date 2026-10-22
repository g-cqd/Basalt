import BasaltCore
import Foundation
import Testing

@testable import BasaltFormats

/// Every quantised tensor of the real `IQ2_M` checkpoint, against `ggml`'s own
/// decoding of the same bytes.
///
/// **Why this exists beside the golden vectors.** `IQuantDequantiserTests` pins
/// two blocks per packing, and `IQuantCodebookTests` pins the lattice tables. A
/// decoder can pass both and still be wrong at the *edges*: on the last block of
/// a tensor whose row count is not what the first block suggested, on a scale
/// nibble that happens to be zero, on a sign byte of `0xFF`, on the one `IQ3_S`
/// super-block in forty-nine tensors whose `qh` byte is `0x80`. Real weights
/// contain all of those and a fixture chosen by hand contains the ones its
/// author thought of.
///
/// So this walks all 297 quantised tensors — 3.5 GB, every block — and compares
/// a digest per packing. The expectations were produced by `ggml`'s
/// `to_float` through its public `ggml_get_type_traits` entry point, so the
/// comparison is against llama.cpp's decoder and not against a second reading
/// of the same specification.
///
/// The digest is streamed a row-chunk at a time rather than materialised,
/// because `per_layer_token_embd.weight` alone is 2.8G weights — 10.5 GiB as
/// fp32, which is more than the machine has.
@Suite("IQ2_M checkpoint sweep")
struct IQuantCheckpointSweepTests {
    /// The checkpoint this work was done for. Kept out of git like every other
    /// fixture; the test skips by name when it is not on the machine.
    static let checkpoint = ModelFixtures.directory
        .appendingPathComponent("gemma-4-E4B-it-UD-IQ2_M.gguf")

    /// Rows decoded at once. Bounded so the largest tensor costs 100 MB of
    /// scratch rather than 10.5 GiB; the digest is identical either way because
    /// rows are contiguous and FNV-1a is a fold.
    static let rowsPerChunk = 4096

    /// FNV-1a 64, resumable.
    private struct Digest {
        var value: UInt64 = 0xcbf2_9ce4_8422_2325

        mutating func absorb(_ byte: UInt8) {
            value ^= UInt64(byte)
            value &*= 0x0000_0100_0000_01b3
        }

        mutating func absorb(_ floats: [Float]) {
            for element in floats {
                let bits = element.bitPattern
                for lane in 0 ..< 4 { absorb(UInt8(truncatingIfNeeded: bits >> (lane * 8))) }
            }
        }

        /// Folds another digest in, most significant byte first — the order
        /// `%016llx` prints and therefore the order the reference was built in.
        mutating func absorb(digest other: UInt64) {
            for lane in (0 ..< 8).reversed() {
                absorb(UInt8(truncatingIfNeeded: other >> (lane * 8)))
            }
        }
    }

    /// One tensor's decoded weights, digested without ever holding them all.
    private func digest(of view: TensorView) throws -> UInt64 {
        var digest = Digest()
        let dimensions = view.shape.dimensions
        let rowCount = dimensions.count >= 2 ? (dimensions.last ?? 1) : 1
        guard rowCount > 1 else {
            var output = MutableTensor(dataType: .float32, shape: view.shape)
            try BlockDequantiser.dequantise(view, into: &output)
            digest.absorb(try output.toFloat32Array())
            return digest.value
        }
        var start = 0
        while start < rowCount {
            let end = min(start + Self.rowsPerChunk, rowCount)
            let slice = try view.rows(start ..< end)
            var output = MutableTensor(dataType: .float32, shape: slice.shape)
            try BlockDequantiser.dequantise(slice, into: &output)
            digest.absorb(try output.toFloat32Array())
            start = end
        }
        return digest.value
    }

    /// The per-packing aggregates, computed by folding each tensor's digest in
    /// file order. Produced from `ggml`, never from this package.
    ///
    /// One number per packing rather than one per tensor because 297 constants
    /// would not fit in a readable file and would not say anything the seven do
    /// not: a single wrong weight anywhere changes exactly one of these, and
    /// which one names the decoder at fault.
    static let expected: [(scheme: QuantisationScheme, tensors: Int, digest: UInt64)] = [
        (.q3_K, 1, 0x9229_763a_0cef_6d9c),
        (.q4_K, 85, 0x1614_946f_ebc5_2565),
        (.iq3_XXS, 15, 0xaa83_5635_8846_0934),
        (.iq3_S, 49, 0x12ab_e1bd_7ec0_4245),
        (.iq2_S, 143, 0x7e77_2d5a_f118_7be9),
        (.iq4_XS, 3, 0x17a1_812a_8ffd_2824),
        (.none(.bfloat16), 1, 0x3606_9713_3517_6555)
    ]

    @Test func `every quantised tensor decodes exactly as llama_cpp decodes it`() throws {
        let url = try ModelFixtures.require(
            Self.checkpoint, "the gemma-4 E4B IQ2_M checkpoint this decoder was written for")
        let weights = try GGUFFormat.load(at: url)

        var folded: [QuantisationScheme: Digest] = [:]
        var counted: [QuantisationScheme: Int] = [:]
        for name in weights.tensorNames {
            let view = try weights.view(of: name)
            let scheme = view.quantisation
            // f32 is the one packing ggml does not convert, having nothing to
            // convert it from. 423 of the 720 tensors are norms and scales.
            guard scheme != .none(.float32) else { continue }
            var digest = folded[scheme] ?? Digest()
            digest.absorb(digest: try self.digest(of: view))
            folded[scheme] = digest
            counted[scheme, default: 0] += 1
        }

        for expectation in Self.expected {
            #expect(
                counted[expectation.scheme] == expectation.tensors,
                Comment(rawValue: "\(expectation.scheme) tensor count"))
            #expect(
                folded[expectation.scheme]?.value == expectation.digest,
                Comment(rawValue: "\(expectation.scheme) decoded differently from ggml"))
        }
        #expect(folded.count == Self.expected.count, "a packing appeared that ggml never digested")
    }

    /// Not one tensor of the file is opaque any more.
    ///
    /// The check the decoders were written for, stated as the loader sees it:
    /// `IQ2_M` is a recipe, and before this the file had six packings of which
    /// five had no decoder. A single `.opaque` here means a tensor nobody can
    /// read, and the model would fail at that tensor rather than at load.
    @Test func `every tensor in the checkpoint resolves to a packing this build decodes`() throws {
        let url = try ModelFixtures.require(
            Self.checkpoint, "the gemma-4 E4B IQ2_M checkpoint this decoder was written for")
        let weights = try GGUFFormat.load(at: url)
        #expect(weights.tensorNames.count == 720)

        var opaque: [String] = []
        for name in weights.tensorNames {
            if case .opaque = try weights.view(of: name).quantisation { opaque.append(name) }
        }
        #expect(opaque.isEmpty, Comment(rawValue: "undecodable: \(opaque.prefix(5))"))
    }

    /// And the runtime declines to *run* it, naming the first thing it cannot
    /// express rather than the family it belongs to.
    ///
    /// **Why this is a test and not a gap.** The file decodes, every tensor
    /// resolves, and the shapes are a llama's everywhere a llama has one — so
    /// a runtime that simply went ahead would produce fluent text. What stops
    /// it is that the checkpoint's local and global blocks have different head
    /// widths, 256 against 512, and this runtime carries one. That is the
    /// refusal the governing rule asks for: the term is named, not ignored.
    ///
    /// Pinned against the real header rather than a synthetic one because the
    /// synthetic fixture is written by the same hand as the check, and the
    /// point of this one is that a checkpoint nobody designed for the test
    /// provokes it.
    @Test func `the runtime refuses the checkpoint by naming what it cannot express`() throws {
        let url = try ModelFixtures.require(
            Self.checkpoint, "the gemma-4 E4B IQ2_M checkpoint this decoder was written for")
        let weights = try GGUFFormat.load(at: url)

        // The header's own numbers, so the refusal below is anchored to them.
        #expect(weights.architecture.architecture == "gemma4")
        #expect(weights.architecture.layerCount == 42)
        #expect(weights.architecture.embeddingDimension == 2560)
        #expect(weights.metadata["gemma4.attention.key_length"]?.intValue == 512)
        #expect(weights.metadata["gemma4.attention.key_length_swa"]?.intValue == 256)
        // The exact shape of the silence. `attention.key_length` is read as
        // *the* head width, so this runtime would carry 512 for all 42 blocks —
        // and 35 of them are 256, which the tensors say plainly: `attn_q` is
        // [2560, 2048] on a local block against [2560, 4096] on a global one,
        // over eight heads either way.
        #expect(weights.architecture.headDimension == 512)
        #expect(try weights.view(of: "blk.0.attn_q.weight").shape.dimensions == [2560, 2048])
        #expect(try weights.view(of: "blk.5.attn_q.weight").shape.dimensions == [2560, 4096])
        #expect(weights.metadata["gemma4.attention.shared_kv_layers"]?.intValue == 18)
        #expect(weights.contains("per_layer_token_embd.weight"))

        do {
            _ = try ArchitectureSupport(of: weights)
            Issue.record(
                """
                the checkpoint was accepted; five sixths of its blocks would run at the wrong \
                head width
                """)
        } catch {
            guard case .unsupportedArchitecture(let feature, _) = error else {
                Issue.record("refused for the wrong kind of reason: \(error)")
                return
            }
            #expect(feature == "per-layer attention geometry")
            #expect(ArchitectureSupport.refusableFeatures.contains(feature))
        }
    }
}
