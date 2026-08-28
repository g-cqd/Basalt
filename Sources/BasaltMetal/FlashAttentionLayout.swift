import BasaltCore

/// Must agree exactly with Flash.metal's threadgroup-memory carve-up (simdgroups/FLASH_SIMDGROUPS, rowsPerSimdgroup/FLASH_ROWS, keysPerBlock/FLASH_KEYS, blockStride/FLASH_BLOCK_STRIDE, maxRegisterFragments/FLASH_MAX_FRAGMENTS) — a byte short and the last simdgroup writes off the end, undiagnosed by the driver.
struct FlashAttentionLayout: Sendable, Hashable {
    static let simdgroups = 2

    static let rowsPerSimdgroup = 8

    static let queryTile = simdgroups * rowsPerSimdgroup

    static let keysPerBlock = 32

    static let blockStride = keysPerBlock + 4

    // 16 is measured — where per-thread cost flattens, the compiler spills instead of allocating.
    static let maxRegisterFragments = 16

    let width: Int

    let outputStride: Int

    let queryStride: Int

    /// Must match the same expression in the shader exactly: width/8 fragments accumulate in registers when at most maxRegisterFragments — wrong, and the last simdgroup writes off the end, undiagnosed.
    let accumulatesInRegisters: Bool

    let byteCount: Int

    /// elementBytes: width of the cache's element type — simdgroup_matrix multiplies need both operands at one type.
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

    func fits(within limit: Int) -> Bool { byteCount <= limit }
}
