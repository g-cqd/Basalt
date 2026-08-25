import BasaltCore
import Testing

@testable import BasaltMetal

/// How much room a region's activations are given, and why it is more than the
/// values need.
///
/// **This is the allocation half of an argument whose other half is a kernel.**
/// The tiled GEMM covers 64 positions per threadgroup whatever the chunk holds,
/// so a 283-position chunk already computes 320 rows; what
/// ``MetalGraphBuilder/activationBytes(of:)`` buys is the room to *write* the 37
/// it throws away, which is what lets the kernel stop testing every staged load
/// for an edge — a ninth of the projections' device time. The rule is small and
/// its failure modes are not: too little room is a read past a buffer, and
/// rounding a single position to 64 would multiply every decode region's
/// activations by 64.
///
/// The end-to-end check that the padded rows stay invisible is not here. It is
/// `MetalDecodeGraphTests`, whose compiled prefills are three to nine positions
/// wide and are compared against the reference backend — so every one of them
/// runs a region that is mostly pad — and `bench.py verify`, whose 795-token
/// prompt chunks into 512 and 283 and matches llama.cpp byte for byte.
@Suite("Activation padding")
struct MetalActivationPaddingTests {
    /// A batched value is rounded up to a whole tile of positions.
    @Test(
        arguments: [
            (positions: 283, padded: 320),  // the benchmark's second prompt chunk
            (positions: 512, padded: 512),  // its first, which needs nothing
            (positions: 2, padded: 64),
            (positions: 64, padded: 64),
            (positions: 65, padded: 128),
        ])
    func `a batched value is rounded up to a whole tile of positions`(
        shape: (positions: Int, padded: Int)
    ) {
        #expect(MetalGraphBuilder.paddedPositions(shape.positions) == shape.padded)
    }

    /// One position is left alone, which is every decode region.
    ///
    /// **The case that matters most and costs nothing to get wrong.** A decode
    /// step's values are one position of a few hundred floats; rounding that to
    /// 64 would take a 30-layer model's intermediates from about 1.9 MB to 120,
    /// for a GEMM the region never dispatches — it runs the GEMV.
    @Test func `a single position is not padded`() throws {
        #expect(MetalGraphBuilder.paddedPositions(1) == 1)
        let row = try TensorShape([576, 1])
        #expect(
            MetalGraphBuilder.activationBytes(of: row) == 576 * 4,
            "a decode region's activations must not be rounded to a GEMM tile")
    }

    /// The bytes cover the padded positions at the value's own leading extent.
    @Test func `a batched value is given room for the rows the GEMM writes`() throws {
        let chunk = try TensorShape([576, 283])
        #expect(MetalGraphBuilder.activationBytes(of: chunk) == 576 * 320 * 4)
        // The widest thing a block holds, so the arithmetic is checked somewhere
        // the leading extent is not the embedding width.
        let feedForward = try TensorShape([1536, 283])
        #expect(MetalGraphBuilder.activationBytes(of: feedForward) == 1536 * 320 * 4)
        // Already whole: no round-up, and so no memory spent on a chunk that
        // needs none.
        let exact = try TensorShape([576, 512])
        #expect(MetalGraphBuilder.activationBytes(of: exact) == 576 * 512 * 4)
    }

    /// A shape the position count cannot be read off is left at its own size.
    ///
    /// A rank-one value has one position by this arithmetic and is not padded; a
    /// value whose element count is not a whole number of leading extents is a
    /// shape this rule has nothing to say about, and inventing a padding for it
    /// would be inventing a row count the GEMM does not agree with.
    @Test func `a shape with no whole position count is left alone`() throws {
        let flat = try TensorShape([576])
        #expect(MetalGraphBuilder.activationBytes(of: flat) == 576 * 4)
        let empty = try TensorShape([1])
        #expect(MetalGraphBuilder.activationBytes(of: empty) == 4)
    }

    /// The padded count is what the projection is dispatched over, so that the
    /// unchecked kernel is the one a padded chunk reaches.
    ///
    /// Not a restatement of the two rules: it is the *join* between them, and the
    /// join is the thing that would silently come apart. Pad the buffers and
    /// leave the kernel choice on the true row count and the tail chunk keeps the
    /// checked kernel — no result changes and the whole change is worth nothing.
    /// Choose the kernel on the padded count and leave the buffers alone and the
    /// staging reads 85 KB past the activations.
    @Test func `a padded chunk reaches the unchecked kernel`() {
        #expect(
            TiledGEMM.float16Weights.kernel(
                inner: 576, weightOffset: 0,
                rows: MetalGraphBuilder.paddedPositions(283), columns: 576)
                == .gemmFloat16WeightsExact)
    }
}
