import BasaltCore

/// How `Flash.metal` carves the threadgroup memory it is handed, computed on
/// the host because the host is what allocates it.
///
/// **Stated once, in two languages, and checked.** The kernel takes a single
/// `threadgroup float *` and cuts four blocks out of it; the encoder sets a byte
/// count. Those two have to agree exactly — a byte short and the last simdgroup
/// writes off the end of the allocation, which the driver does not diagnose. So
/// the arithmetic lives here, beside the constants it mirrors, and
/// ``FlashAttentionLayoutTests`` re-derives it from the kernel's own geometry.
///
/// The head dimension is the only free variable: everything else is fixed by
/// the kernel's 32-row query tile and 32-position key block.
struct FlashAttentionLayout: Sendable, Hashable {
    /// Simdgroups per threadgroup. `FLASH_SIMDGROUPS`.
    ///
    /// Two rather than four: everything a threadgroup carves is proportional to
    /// the query rows it owns, so doubling the simdgroups doubles the scratch
    /// for the same arithmetic — which lowers how many threadgroups a core holds
    /// and puts a 128-wide head over the 32 KiB ceiling.
    static let simdgroups = 2

    /// Query rows one simdgroup owns. `FLASH_ROWS`.
    static let rowsPerSimdgroup = 8

    /// Query rows one threadgroup covers, which is the grid's x extent.
    static let queryTile = simdgroups * rowsPerSimdgroup

    /// Cached positions scored per pass. `FLASH_KEYS`.
    static let keysPerBlock = 32

    /// Row stride of the score and weight blocks. `FLASH_BLOCK_STRIDE` — four
    /// elements wider than the block so the eight rows of a simdgroup's tile
    /// start on eight different banks.
    static let blockStride = keysPerBlock + 4

    /// The head, rounded up to a `simdgroup_matrix` fragment.
    let width: Int

    /// Row stride of the fp32 output accumulator.
    let outputStride: Int

    /// Row stride of the staged query, in cache elements.
    let queryStride: Int

    /// Bytes of threadgroup memory one threadgroup needs.
    let byteCount: Int

    /// - Parameters:
    ///   - headDimension: elements in one attention head.
    ///   - elementBytes: width of the cache's element type, which the staged
    ///     query and the softmax weights are also stored in — the matrix units
    ///     take both operands of a multiply at one type.
    /// - Complexity: O(1).
    init(headDimension: Int, elementBytes: Int) {
        let width = (headDimension + 7) & ~7
        self.width = width
        self.outputStride = width + 4
        self.queryStride = width + 8
        let slots = Self.simdgroups * Self.rowsPerSimdgroup
        self.byteCount =
            slots
            * ((outputStride + Self.blockStride) * MemoryLayout<Float>.stride
                + (queryStride + Self.blockStride) * elementBytes)
    }

    /// Whether a threadgroup's scratch fits in `limit` bytes.
    ///
    /// The one reason the flash path is declined. Above roughly a 128-wide head
    /// on a 32 KiB device the four accumulators no longer fit, and the caller
    /// keeps the split reduction — which is correct at every shape, only slower.
    ///
    /// - Complexity: O(1).
    func fits(within limit: Int) -> Bool { byteCount <= limit }
}
