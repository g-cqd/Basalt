import BasaltCore

extension MetalKernel {
    /// Tile height override for packed GEMMs (`nil`: auto — `128` for `q6_K` at multiples of 128 rows where halving
    /// its heavier weight-unpack work wins ~5%, `64` otherwise; `64` or `128` forces one height for A/B tests).
    @TaskLocal static var packedTileRows: Int?

    /// Optional override forcing native `simdgroup_bfloat8x8` BF16 GEMMs on or off for A/B and parity tests.
    @TaskLocal static var preferNativeBFloatGEMM: Bool?

    /// Whether a packed GEMM for `scheme` and `rows` should use the 128-row `_tall` variant.
    static func prefersTallPackedTile(for scheme: QuantisationScheme, rows: Int) -> Bool {
        if let override = packedTileRows { return override == 128 }
        return scheme == .q6_K && rows >= 128 && rows.isMultiple(of: 128)
    }

    /// The packed-weight GEMM for `scheme`, or `nil` for a packing that has none. Named rather than computed: a kernel name
    /// a typo produced would fail at pipeline creation, but one that existed and was the wrong variant would not.
    static func packedGEMM(
        for scheme: QuantisationScheme, narrow: Bool, gated: Bool, tall: Bool = false
    ) -> MetalKernel? {
        let table: [MetalKernel]
        switch scheme {
            case .q4_K:
                table = [
                    .gemmQ4_KFloat32, .gemmQ4_KFloat16, .gemmQ4_KFloat32Gated, .gemmQ4_KFloat16Gated,
                    .gemmQ4_KFloat32Tall, .gemmQ4_KFloat16Tall, .gemmQ4_KFloat32GatedTall,
                    .gemmQ4_KFloat16GatedTall
                ]
            case .q5_K:
                table = [
                    .gemmQ5_KFloat32, .gemmQ5_KFloat16, .gemmQ5_KFloat32Gated, .gemmQ5_KFloat16Gated,
                    .gemmQ5_KFloat32Tall, .gemmQ5_KFloat16Tall, .gemmQ5_KFloat32GatedTall,
                    .gemmQ5_KFloat16GatedTall
                ]
            case .q6_K:
                table = [
                    .gemmQ6_KFloat32, .gemmQ6_KFloat16, .gemmQ6_KFloat32Gated, .gemmQ6_KFloat16Gated,
                    .gemmQ6_KFloat32Tall, .gemmQ6_KFloat16Tall, .gemmQ6_KFloat32GatedTall,
                    .gemmQ6_KFloat16GatedTall
                ]
            case .q8_0:
                table = [
                    .gemmQ8_0Float32, .gemmQ8_0Float16, .gemmQ8_0Float32Gated, .gemmQ8_0Float16Gated,
                    .gemmQ8_0Float32, .gemmQ8_0Float16, .gemmQ8_0Float32Gated, .gemmQ8_0Float16Gated
                ]
            case .q4_0:
                table = [
                    .gemmQ4_0Float32, .gemmQ4_0Float16, .gemmQ4_0Float32Gated, .gemmQ4_0Float16Gated,
                    .gemmQ4_0Float32, .gemmQ4_0Float16, .gemmQ4_0Float32Gated, .gemmQ4_0Float16Gated
                ]
            case .mxfp4:
                table = [
                    .gemmMXFP4Float32, .gemmMXFP4Float16, .gemmMXFP4Float32Gated, .gemmMXFP4Float16Gated,
                    .gemmMXFP4Float32, .gemmMXFP4Float16, .gemmMXFP4Float32Gated, .gemmMXFP4Float16Gated
                ]
            case .nvfp4:
                table = [
                    .gemmNVFP4Float32, .gemmNVFP4Float16, .gemmNVFP4Float32Gated, .gemmNVFP4Float16Gated,
                    .gemmNVFP4Float32, .gemmNVFP4Float16, .gemmNVFP4Float32Gated, .gemmNVFP4Float16Gated
                ]
            case .tq1_0:
                table = [
                    .gemmTQ1_0Float32, .gemmTQ1_0Float16, .gemmTQ1_0Float32Gated, .gemmTQ1_0Float16Gated,
                    .gemmTQ1_0Float32, .gemmTQ1_0Float16, .gemmTQ1_0Float32Gated, .gemmTQ1_0Float16Gated
                ]
            case .tq2_0:
                table = [
                    .gemmTQ2_0Float32, .gemmTQ2_0Float16, .gemmTQ2_0Float32Gated, .gemmTQ2_0Float16Gated,
                    .gemmTQ2_0Float32, .gemmTQ2_0Float16, .gemmTQ2_0Float32Gated, .gemmTQ2_0Float16Gated
                ]
            default: return nil
        }
        return table[(tall ? 4 : 0) + (gated ? 2 : 0) + (narrow ? 1 : 0)]
    }

    /// Positions the packed GEMM `self` covers per threadgroup.
    var packedTileRows: Int { rawValue.hasSuffix("_tall") ? 128 : 64 }
}
