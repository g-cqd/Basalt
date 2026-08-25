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

    /// Output fragments a simdgroup may hold in registers. `FLASH_MAX_FRAGMENTS`.
    ///
    /// Sixteen, measured rather than chosen: specialising the kernel at every
    /// width and reading `maxTotalThreadsPerThreadgroup` back shows the cost per
    /// thread rising to sixteen fragments and then flattening, which is the
    /// compiler spilling instead of allocating. See `Flash.metal`.
    static let maxRegisterFragments = 16

    /// The head, rounded up to a `simdgroup_matrix` fragment.
    let width: Int

    /// Row stride of the fp32 output accumulator.
    let outputStride: Int

    /// Row stride of the staged query, in cache elements.
    let queryStride: Int

    /// Whether the kernel keeps its output accumulator in registers, which is
    /// what decides ``byteCount``.
    ///
    /// **The two ends of this have to agree exactly and neither can check the
    /// other**, so the rule is one expression here and the same one expression in
    /// the shader: a head of `width / 8` fragments accumulates in registers when
    /// that is at most ``maxRegisterFragments``. Sized wrongly, the last
    /// simdgroup writes off the end of an allocation the driver does not
    /// diagnose.
    let accumulatesInRegisters: Bool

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
        let inRegisters = width / 8 <= Self.maxRegisterFragments
        self.accumulatesInRegisters = inRegisters
        let slots = Self.simdgroups * Self.rowsPerSimdgroup
        self.byteCount =
            slots
            * (((inRegisters ? 0 : outputStride) + Self.blockStride)
                * MemoryLayout<Float>.stride
                + (queryStride + Self.blockStride) * elementBytes)
    }

    /// Whether a threadgroup's scratch fits in `limit` bytes.
    ///
    /// One of the two reasons the flash path is declined — the other being a
    /// pipeline the device will not specialise. Past a 208-wide head on a 32 KiB
    /// device the blocks no longer fit and the caller keeps the split reduction,
    /// which is correct at every shape and only slower.
    ///
    /// Not monotone-looking but monotone: the register form drops the largest of
    /// the four blocks, so a 128-wide head needs 13 KiB where a 136-wide one
    /// needs 23. The step is upward, which is what the search in
    /// ``MetalFlashAttentionTests`` relies on.
    ///
    /// - Complexity: O(1).
    func fits(within limit: Int) -> Bool { byteCount <= limit }
}
