import BasaltCore

/// What a header may declare about an MLX packed affine tensor, checked before any of it becomes an offset, a dimension or a
/// divisor. Every number here comes from files the loader does not control.
///
/// Source of the layout (ml-explore/mlx `mlx/ops.cpp`, commit 303763f1a8f07d7f56681adea360eefeb1fbefdb): `affine_quantize` accepts
/// 1, 2, 3, 4, 5, 6 and 8 bits; the packed last dimension is `weights * bits / 32` words, so unpacking is `words * 32 / bits`; scales
/// and biases have the weight's shape with the last dimension divided by the group size, and the weight's floating dtype.
enum MLXPackedLayout {
    /// The widths the decoder reads: those that divide a 32-bit word, the same rule as `BlockDequantiser`. MLX also defines 3, 5
    /// and 6 bits, whose words hold a fractional number of weights; they are refused here by name, so a later byte-count mismatch
    /// does not stand in for the reason.
    ///
    /// - Throws: `EngineError.unsupportedQuantisation` naming the width.
    static func requireDecodable(bits: Int) throws(EngineError) {
        if bits > 0, bits <= 8, 32 % bits == 0 { return }
        if [3, 5, 6].contains(bits) {
            throw EngineError.unsupportedQuantisation(
                "MLX affine at \(bits) bits: MLX defines it, but its words hold a fractional number of weights "
                    + "and the decoder reads 1, 2, 4 and 8")
        }
        throw EngineError.unsupportedQuantisation(
            "MLX affine at \(bits) bits: MLX defines 1, 2, 3, 4, 5, 6 and 8, and the decoder reads 1, 2, 4 and 8")
    }

    /// Weights in the contiguous dimension of a tensor stored as `words` 32-bit words, computed as `words * 32 / bits` so that it
    /// stays exact for any width MLX defines.
    ///
    /// - Throws: `EngineError.malformedField` if the product overflows or `bits` does not divide it evenly.
    static func weightExtent(words: Int, bits: Int) throws(EngineError) -> Int {
        let (wide, overflow) = words.multipliedReportingOverflow(by: 32)
        guard bits > 0, !overflow, wide % bits == 0 else {
            throw EngineError.malformedField(
                "a packed extent of \(words) words does not unpack to a whole number of \(bits)-bit weights")
        }
        return wide / bits
    }

    /// The shape, outermost first, that scales and biases must have for a weight whose unpacked contiguous extent is
    /// `weightExtent`: the weight's `leading` dimensions (all but the last), then one entry per group.
    ///
    /// - Throws: `EngineError.misalignedTensor` if the extent is not a whole number of groups.
    static func planeShape(
        leading: [Int], weightExtent: Int, groupSize: Int
    ) throws(EngineError) -> [Int] {
        guard groupSize > 0, weightExtent % groupSize == 0 else {
            throw EngineError.misalignedTensor(elements: weightExtent, blockSize: groupSize)
        }
        return leading + [weightExtent / groupSize]
    }
}
