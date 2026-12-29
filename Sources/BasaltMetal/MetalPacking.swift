import BasaltCore

/// GEMV kernel, dequantise kernel, and unit count must agree per scheme — a mismatch reads the right bytes into the wrong outputs, a working model with a subtly wrong vocabulary.
struct MetalPacking: Sendable {
    let gemv: MetalKernel
    let dequantise: MetalKernel

    /// Declared beside the fp32 decoder so a packing can't ship one without the other.
    let dequantiseHalf: MetalKernel

    /// The decoder for the one row a token identifier names; nil only for a packing with no Metal decoder at all.
    let gather: MetalKernel?

    let weightsPerUnit: Int

    /// Whether scale/bias arrive in sibling tensors rather than in the block — decides how many buffers the kernel must be bound.
    let hasSiblingPlanes: Bool

    func unitCount(forElements elements: Int) -> Int { elements / weightsPerUnit }

    /// weightsPerUnit is always the weights four packed bytes decode to — sized at four bytes so lane l reads contiguously after lane l-1 (one 128-byte run instead of 32 scattered reads).
    static func of(_ scheme: QuantisationScheme) -> MetalPacking? {
        switch scheme {
            case .q4_0:
                MetalPacking(
                    gemv: .gemvQ4_0Block, dequantise: .dequantiseQ4_0,
                    dequantiseHalf: .dequantiseHalfQ4_0, gather: .gatherQ4_0, weightsPerUnit: 8,
                    hasSiblingPlanes: false)
            case .q4_1:
                MetalPacking(
                    gemv: .gemvQ4_1, dequantise: .dequantiseQ4_1,
                    dequantiseHalf: .dequantiseHalfQ4_1, gather: .gatherQ4_1, weightsPerUnit: 8,
                    hasSiblingPlanes: false)
            case .q5_0:
                MetalPacking(
                    gemv: .gemvQ5_0, dequantise: .dequantiseQ5_0,
                    dequantiseHalf: .dequantiseHalfQ5_0, gather: .gatherQ5_0, weightsPerUnit: 8,
                    hasSiblingPlanes: false)
            case .q5_1:
                MetalPacking(
                    gemv: .gemvQ5_1, dequantise: .dequantiseQ5_1,
                    dequantiseHalf: .dequantiseHalfQ5_1, gather: .gatherQ5_1, weightsPerUnit: 8,
                    hasSiblingPlanes: false)
            // One byte per weight, so four bytes are four weights. The GEMV is the super-block form (four lanes to a block),
            // like `q4_K`'s; the dequantise and gather paths keep the per-unit decoder.
            case .q8_0:
                MetalPacking(
                    gemv: .gemvQ8_0Block, dequantise: .dequantiseQ8_0,
                    dequantiseHalf: .dequantiseHalfQ8_0, gather: .gatherQ8_0, weightsPerUnit: 4,
                    hasSiblingPlanes: false)
            // Four of the 128 nibble bytes, so one simdgroup covers a whole super-block's nibble plane in one contiguous read.
            // The GEMV is the super-block form; the dequantise and gather paths keep
            // the per-unit decoder, which is the right shape for a flat write.
            case .q4_K:
                MetalPacking(
                    gemv: .gemvQ4_KBlock, dequantise: .dequantiseQ4_K,
                    dequantiseHalf: .dequantiseHalfQ4_K, gather: .gatherQ4_K, weightsPerUnit: 8,
                    hasSiblingPlanes: false)
            case .q5_K:
                MetalPacking(
                    gemv: .gemvQ5_KBlock, dequantise: .dequantiseQ5_K,
                    dequantiseHalf: .dequantiseHalfQ5_K, gather: .gatherQ5_K, weightsPerUnit: 8,
                    hasSiblingPlanes: false)
            // Two bits a weight, so one byte holds four weights at four shifts and a unit's four outputs are contiguous, sharing one scale byte.
            case .q2_K:
                MetalPacking(
                    gemv: .gemvQ2_K, dequantise: .dequantiseQ2_K,
                    dequantiseHalf: .dequantiseHalfQ2_K, gather: .gatherQ2_K, weightsPerUnit: 4,
                    hasSiblingPlanes: false)
            // Same unit geometry as q2_K: four contiguous outputs sharing one 6-bit scale, plus a subtractive bit from the mask plane.
            case .q3_K:
                MetalPacking(
                    gemv: .gemvQ3_K, dequantise: .dequantiseQ3_K,
                    dequantiseHalf: .dequantiseHalfQ3_K, gather: .gatherQ3_K, weightsPerUnit: 4,
                    hasSiblingPlanes: false)
            // One interleave position: four outputs at strides of 32 inside a 128-weight half-block — the only decoder whose outputs aren't contiguous, so it alone emits scalars.
            case .q6_K:
                MetalPacking(
                    gemv: .gemvQ6_KBlock, dequantise: .dequantiseQ6_K,
                    dequantiseHalf: .dequantiseHalfQ6_K, gather: .gatherQ6_K, weightsPerUnit: 4,
                    hasSiblingPlanes: false)
            case .iq4_NL:
                MetalPacking(
                    gemv: .gemvIQ4_NL, dequantise: .dequantiseIQ4_NL,
                    dequantiseHalf: .dequantiseHalfIQ4_NL, gather: .gatherIQ4_NL, weightsPerUnit: 8,
                    hasSiblingPlanes: false)
            case .iq4_XS:
                MetalPacking(
                    gemv: .gemvIQ4_XS, dequantise: .dequantiseIQ4_XS,
                    dequantiseHalf: .dequantiseHalfIQ4_XS, gather: .gatherIQ4_XS, weightsPerUnit: 8,
                    hasSiblingPlanes: false)
            case .mxfp4, .nvfp4, .tq1_0, .tq2_0:
                Self.microscalingPacking(of: scheme)
            case .mlxAffine(let bits, let groupSize):
                Self.mlxPacking(bits: bits, groupSize: groupSize)
            case .iq2_S, .iq3_XXS, .iq3_S, .kivi4, .kivi2, .tq4, .tq2: nil
            case .none, .opaque: nil
        }
    }

    private static func microscalingPacking(of scheme: QuantisationScheme) -> MetalPacking? {
        switch scheme {
            case .mxfp4:
                MetalPacking(
                    gemv: .gemvMXFP4, dequantise: .dequantiseMXFP4,
                    dequantiseHalf: .dequantiseHalfMXFP4, gather: .gatherMXFP4, weightsPerUnit: 8,
                    hasSiblingPlanes: false)
            case .nvfp4:
                MetalPacking(
                    gemv: .gemvNVFP4, dequantise: .dequantiseNVFP4,
                    dequantiseHalf: .dequantiseHalfNVFP4, gather: .gatherNVFP4, weightsPerUnit: 8,
                    hasSiblingPlanes: false)
            case .tq1_0:
                MetalPacking(
                    gemv: .gemvTQ1_0, dequantise: .dequantiseTQ1_0,
                    dequantiseHalf: .dequantiseHalfTQ1_0, gather: .gatherTQ1_0, weightsPerUnit: 16,
                    hasSiblingPlanes: false)
            case .tq2_0:
                MetalPacking(
                    gemv: .gemvTQ2_0, dequantise: .dequantiseTQ2_0,
                    dequantiseHalf: .dequantiseHalfTQ2_0, gather: .gatherTQ2_0, weightsPerUnit: 4,
                    hasSiblingPlanes: false)
            default: nil
        }
    }

    private static func mlxPacking(bits: Int, groupSize: Int) -> MetalPacking? {
        switch bits {
            case 4 where groupSize % 8 == 0:
                MetalPacking(
                    gemv: .gemvMLX4, dequantise: .dequantiseMLX4,
                    dequantiseHalf: .dequantiseHalfMLX4, gather: .gatherMLX4, weightsPerUnit: 8,
                    hasSiblingPlanes: true)
            case 8 where groupSize % 4 == 0:
                MetalPacking(
                    gemv: .gemvMLX8, dequantise: .dequantiseMLX8,
                    dequantiseHalf: .dequantiseHalfMLX8, gather: .gatherMLX8, weightsPerUnit: 4,
                    hasSiblingPlanes: true)
            default: nil
        }
    }

    static let supported: Set<QuantisationScheme> = [
        .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q2_K, .q3_K, .q4_K, .q5_K, .q6_K,
        .iq4_NL, .iq4_XS, .mxfp4, .nvfp4, .tq1_0, .tq2_0,
        .mlxAffine(bits: 4, groupSize: 32),
        .mlxAffine(bits: 4, groupSize: 64),
        .mlxAffine(bits: 4, groupSize: 128),
        .mlxAffine(bits: 8, groupSize: 32),
        .mlxAffine(bits: 8, groupSize: 64),
        .mlxAffine(bits: 8, groupSize: 128),
        .none(.float16), .none(.bfloat16), .none(.float32)
    ]
}
