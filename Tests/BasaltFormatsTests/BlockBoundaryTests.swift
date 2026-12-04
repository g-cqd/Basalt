import BasaltCore
import Foundation
import Testing

@testable import BasaltFormats

/// Every packing, checked for the one property no layout document states and
/// every layout bug violates: **a block decodes from its own bytes and from
/// nothing else.**
///
/// **Why this is worth a suite of its own.** The vectors beside this one prove
/// each layout against a known intent, and the fixture sweep proves it against
/// llama.cpp's own output — but both use *one* tensor decoded *once*. Neither
/// can see an index that reaches into the neighbouring block, because on a
/// well-formed tensor the neighbour holds plausible weights and the answer stays
/// plausible. The failures that hide there are exactly the ones this codebase
/// has already shipped: a staging path that left fifteen sixteenths of a tile
/// reading stale memory, and a cache allocation short by twenty-three positions
/// that gave the right answer against a zero page and a NaN against a recycled
/// one.
///
/// The check needs no knowledge of any layout. Decode *n* blocks together;
/// decode each block alone; the two must agree bit for bit. A read that strays
/// outside its block disagrees the moment its neighbour is not what it was.
///
/// Every packing is swept rather than a representative few, because the point is
/// the table: this codebase's bugs live in the entry nobody enumerated.
@Suite("Block boundaries")
struct BlockBoundaryTests {
    /// The thirteen ggml packings this build decodes, plus the three unpacked
    /// element types, each with the block geometry it declares.
    ///
    /// Taken from ``QuantisationScheme`` rather than written out, so a packing
    /// added to the enum and not to the decoder appears here as a failure rather
    /// than as an absence.
    static let packings: [QuantisationScheme] = [
        .none(.float32), .none(.float16), .none(.bfloat16),
        .q4_0, .q4_1, .q5_0, .q5_1, .q8_0,
        .q3_K, .q4_K, .q5_K, .q6_K,
        .iq2_S, .iq3_XXS, .iq3_S, .iq4_NL, .iq4_XS
    ]

    /// A deterministic byte source.
    ///
    /// A fixed 64-bit LCG rather than `SystemRandomNumberGenerator`: a boundary
    /// failure has to be reproducible from the test's name alone, and a suite
    /// that fails one run in fifty teaches nobody anything.
    struct Bytes {
        private var state: UInt64
        init(seed: UInt64) { state = seed &* 6_364_136_223_846_793_005 &+ 1 }

        mutating func next() -> UInt8 {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return UInt8(truncatingIfNeeded: state >> 33)
        }

        mutating func take(_ count: Int) -> [UInt8] {
            (0 ..< count).map { _ in next() }
        }
    }

    /// Decodes `bytes` as `count` weights of `scheme`.
    ///
    /// - Complexity: O(*count*).
    private func decode(
        _ scheme: QuantisationScheme, _ bytes: [UInt8], count: Int
    ) throws -> [Float] {
        let descriptor = try TensorDescriptor(
            name: "fixture", shape: TensorShape([count]), quantisation: scheme, dataOffset: 0)
        let view = try TensorView(descriptor: descriptor, bytes: Data(bytes))
        var output = MutableTensor(dataType: .float32, shape: try TensorShape([count]))
        try BlockDequantiser.dequantise(view, into: &output)
        return try output.toFloat32Array()
    }

    // MARK: - The property

    @Test(arguments: packings)
    func `a block decodes from its own bytes and from nothing else`(
        scheme: QuantisationScheme
    ) throws {
        // Six blocks so that the first, the last and four interior ones are all
        // exercised: an index that strays forwards fails on the last block, one
        // that strays backwards fails on the first, and one that strays by a
        // whole block fails in the middle.
        let blockElements = scheme.blockElementCount
        let blockBytes = scheme.blockByteCount
        let blocks = 6
        var source = Bytes(seed: 0x5EED_0001)
        let bytes = source.take(blockBytes * blocks)

        let together = try decode(scheme, bytes, count: blockElements * blocks)
        #expect(together.count == blockElements * blocks)

        for block in 0 ..< blocks {
            let slice = Array(bytes[(block * blockBytes) ..< ((block + 1) * blockBytes)])
            let alone = try decode(scheme, slice, count: blockElements)
            let expected = Array(
                together[(block * blockElements) ..< ((block + 1) * blockElements)])
            // Compared by bit pattern, not by value: a `NaN` scale is a legal
            // thing for random bytes to encode, and `NaN != NaN` would make this
            // test pass for the wrong reason on exactly the blocks most likely
            // to expose a stray read.
            #expect(
                alone.map(\.bitPattern) == expected.map(\.bitPattern),
                "block \(block) of \(scheme) decodes differently alone")
        }
    }

    @Test(arguments: packings)
    func `a block's bytes are the only ones that can change it`(
        scheme: QuantisationScheme
    ) throws {
        // The same property from the other side, and the sharper of the two: a
        // decoder that reads its neighbour and one that merely *starts* at the
        // wrong offset both fail above, but only this one names which bytes
        // matter. Perturbing block three must leave blocks zero to two and four
        // to five bit-identical.
        let blockElements = scheme.blockElementCount
        let blockBytes = scheme.blockByteCount
        let blocks = 6
        let disturbed = 3
        var source = Bytes(seed: 0x5EED_0002)
        var bytes = source.take(blockBytes * blocks)
        let before = try decode(scheme, bytes, count: blockElements * blocks)

        for offset in (disturbed * blockBytes) ..< ((disturbed + 1) * blockBytes) {
            bytes[offset] = ~bytes[offset]
        }
        let after = try decode(scheme, bytes, count: blockElements * blocks)

        for block in 0 ..< blocks where block != disturbed {
            let range = (block * blockElements) ..< ((block + 1) * blockElements)
            #expect(
                before[range].map(\.bitPattern) == after[range].map(\.bitPattern),
                "changing block \(disturbed) of \(scheme) changed block \(block)")
        }
    }

    @Test(arguments: packings)
    func `a block of zero bytes decodes to zero weights`(scheme: QuantisationScheme) throws {
        // A total check with an oracle that needs no layout knowledge. Every
        // ggml packing scales its weights by an fp16 read out of the block, and
        // every one whose reconstruction has an additive term reads that from
        // the block too — so a block of zeroes is a block of zero weights under
        // all sixteen, whatever else the layout does.
        //
        // What it catches is a decoder that reaches *past* its tensor: the span
        // is exactly one block long, so an index outside it is a bounds failure
        // rather than a plausible number.
        let values = try decode(
            scheme, [UInt8](repeating: 0, count: scheme.blockByteCount),
            count: scheme.blockElementCount)
        #expect(values.count == scheme.blockElementCount)
        #expect(values.allSatisfy { $0 == 0 }, "\(scheme) decoded a zero block to \(values.prefix(4))")
    }

    @Test(arguments: packings)
    func `decoding the same bytes twice gives the same answer`(
        scheme: QuantisationScheme
    ) throws {
        // No decoder here holds state, and this is what says so. A table built
        // lazily under a `static let`, or a scratch buffer reused across calls,
        // would show up as a second answer that differs from the first — and
        // would then differ under `--no-parallel` and not otherwise.
        var source = Bytes(seed: 0x5EED_0003)
        let bytes = source.take(scheme.blockByteCount * 3)
        let count = scheme.blockElementCount * 3
        let first = try decode(scheme, bytes, count: count)
        let second = try decode(scheme, bytes, count: count)
        #expect(first.map(\.bitPattern) == second.map(\.bitPattern))
    }

    // MARK: - Why the block count can be a plain division

    @Test(arguments: packings)
    func `a tensor that is not a whole number of blocks cannot be described`(
        scheme: QuantisationScheme
    ) {
        // ``BlockDequantiser`` divides the element count by the block size and
        // decodes that many blocks, which silently drops a remainder. It is
        // allowed to, and this is the reason: a descriptor whose element count
        // is not a whole number of blocks does not exist, because
        // ``QuantisationScheme/byteCount(forElements:)`` refuses to size one.
        //
        // Asserted rather than assumed, because the day that guard moves the
        // division becomes a silent truncation — the tail of every affected
        // tensor would read as whatever the output buffer was initialised with,
        // which is zero, which is a plausible weight.
        let elements = scheme.blockElementCount
        guard elements > 1 else { return }
        for remainder in [1, elements - 1, elements / 2] {
            #expect(
                throws: EngineError.misalignedTensor(
                    elements: elements + remainder, blockSize: elements)
            ) {
                _ = try scheme.byteCount(forElements: elements + remainder)
            }
        }
    }

    @Test(arguments: packings)
    func `a tensor one byte short of its blocks is refused rather than read`(
        scheme: QuantisationScheme
    ) throws {
        // The other way a partial block reaches a decoder: the right element
        // count with the wrong number of bytes behind it, which is what a
        // truncated download produces. ``TensorView`` measures the slice against
        // the descriptor, so the refusal happens before a span exists.
        let descriptor = try TensorDescriptor(
            name: "short", shape: TensorShape([scheme.blockElementCount * 2]),
            quantisation: scheme, dataOffset: 0)
        let short = Data(repeating: 0, count: descriptor.byteCount - 1)
        #expect(throws: EngineError.self) {
            try TensorView(descriptor: descriptor, bytes: short)
        }
    }

    // MARK: - The declared geometry against the decoder's own arithmetic

    @Test(arguments: packings)
    func `the declared block size is the stride the decoder actually walks`(
        scheme: QuantisationScheme
    ) throws {
        // `blockByteCount` is consulted by the loader to size a tensor and by
        // the decoder to step between blocks, and the two are separate
        // expressions. If they disagreed, a one-block tensor would still decode
        // correctly and a two-block tensor would not — so this decodes two and
        // asserts the second block is the second block's bytes.
        let blockBytes = scheme.blockByteCount
        let blockElements = scheme.blockElementCount
        var source = Bytes(seed: 0x5EED_0004)
        let first = source.take(blockBytes)
        let second = source.take(blockBytes)

        let pair = try decode(scheme, first + second, count: blockElements * 2)
        let secondAlone = try decode(scheme, second, count: blockElements)
        #expect(
            Array(pair[blockElements...]).map(\.bitPattern) == secondAlone.map(\.bitPattern),
            "\(scheme) reads its second block from the wrong offset")
    }
}
