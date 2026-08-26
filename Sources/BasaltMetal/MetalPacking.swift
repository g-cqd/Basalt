import BasaltCore

/// How one quantisation scheme is decoded on the GPU.
///
/// The mapping is a type rather than two switches because the GEMV kernel, the
/// dequantise kernel and the unit count must agree: `Q6_K`'s unit is one
/// interleave position and `Q4_K`'s is a 64-weight sub-block pair, and a kernel
/// dispatched with the other's unit count would read the right bytes into the
/// wrong outputs — the failure that looks like a working model with a subtly
/// wrong vocabulary.
struct MetalPacking: Sendable {
    let gemv: MetalKernel
    let dequantise: MetalKernel

    /// The same decoder writing fp16, for a compiled prefill region's resident
    /// weights. Named beside the fp32 one so a packing cannot ship one without
    /// the other.
    let dequantiseHalf: MetalKernel

    /// The same decoder reading the one row a token identifier names, or `nil`
    /// for a packing this file has no gather for at all.
    ///
    /// **This used to be `nil` for MLX, and the reason it gave was wrong.** The
    /// stated obstacle was that a sibling plane is indexed by group rather than
    /// by byte, so a gather would need two more offsets computed on the device
    /// from a token the host has not seen. Every clause of that is true and the
    /// conclusion does not follow: ``MetalPacking/gemv`` computes exactly those
    /// offsets, on the device, from a row index the host has not seen either —
    /// `groupBase = row * groupsPerRow`, once per output row of every
    /// projection in the model. Substituting `tokens[slot]` for the row index is
    /// the entire difference, and it cost two buffer bindings and four
    /// constants. What the refusal actually bought was that no MLX checkpoint
    /// could chain its decode steps, which is the machinery every measured win
    /// on this project came from.
    ///
    /// `nil` remains a refusal with a reason for the schemes that still have
    /// one: a packing with no Metal decoder at all.
    let gather: MetalKernel?

    /// Weights one unit of work decodes.
    let weightsPerUnit: Int

    /// Whether the scale and bias arrive in sibling tensors rather than in the
    /// block, which decides how many buffers the kernel is bound.
    let hasSiblingPlanes: Bool

    /// Units needed to cover `elements` weights.
    ///
    /// - Complexity: O(1).
    func unitCount(forElements elements: Int) -> Int { elements / weightsPerUnit }

    /// The packing for `scheme`, or `nil` when no kernel here reads it.
    ///
    /// **Every `weightsPerUnit` here is the number of weights four packed bytes
    /// decode to**, and that is the whole reason the numbers look arbitrary.
    /// Sizing the unit at four bytes is what makes lane `l` read the bytes
    /// immediately after lane `l-1`: one warp-wide access becomes one contiguous
    /// 128-byte run instead of thirty-two scattered ones. The first version of
    /// this file used a whole block per unit — the obvious decomposition, and
    /// correct — and ran Q4_K decode at 10 GB/s against a 55 GB/s roof.
    ///
    /// `nil` is not a failure: ``BackendCapabilities/supportedQuantisations``
    /// reports exactly the schemes this returns a value for, so the dispatcher
    /// routes an unreadable packing to a backend that can unpack it first.
    ///
    /// - Complexity: O(1).
    static func of(_ scheme: QuantisationScheme) -> MetalPacking? {
        switch scheme {
        // Four nibble bytes: four low nibbles and the four high nibbles that are
        // sixteen output positions further on.
        case .q4_0:
            MetalPacking(gemv: .gemvQ4_0, dequantise: .dequantiseQ4_0,
                dequantiseHalf: .dequantiseHalfQ4_0, gather: .gatherQ4_0, weightsPerUnit: 8,
                hasSiblingPlanes: false)
        case .q4_1:
            MetalPacking(gemv: .gemvQ4_1, dequantise: .dequantiseQ4_1,
                dequantiseHalf: .dequantiseHalfQ4_1, gather: .gatherQ4_1, weightsPerUnit: 8,
                hasSiblingPlanes: false)
        case .q5_0:
            MetalPacking(gemv: .gemvQ5_0, dequantise: .dequantiseQ5_0,
                dequantiseHalf: .dequantiseHalfQ5_0, gather: .gatherQ5_0, weightsPerUnit: 8,
                hasSiblingPlanes: false)
        case .q5_1:
            MetalPacking(gemv: .gemvQ5_1, dequantise: .dequantiseQ5_1,
                dequantiseHalf: .dequantiseHalfQ5_1, gather: .gatherQ5_1, weightsPerUnit: 8,
                hasSiblingPlanes: false)
        // One byte per weight, so four bytes are four weights.
        case .q8_0:
            MetalPacking(gemv: .gemvQ8_0, dequantise: .dequantiseQ8_0,
                dequantiseHalf: .dequantiseHalfQ8_0, gather: .gatherQ8_0, weightsPerUnit: 4,
                hasSiblingPlanes: false)
        // Four of the 128 nibble bytes, so one simdgroup covers a whole
        // super-block's nibble plane in a single contiguous read.
        case .q4_K:
            MetalPacking(gemv: .gemvQ4_K, dequantise: .dequantiseQ4_K,
                dequantiseHalf: .dequantiseHalfQ4_K, gather: .gatherQ4_K, weightsPerUnit: 8,
                hasSiblingPlanes: false)
        case .q5_K:
            MetalPacking(gemv: .gemvQ5_K, dequantise: .dequantiseQ5_K,
                dequantiseHalf: .dequantiseHalfQ5_K, gather: .gatherQ5_K, weightsPerUnit: 8,
                hasSiblingPlanes: false)
        // One interleave position: four outputs at strides of 32 inside a
        // 128-weight half-block. The only decoder whose outputs are not a
        // contiguous run, which is why it alone emits scalars.
        case .q6_K:
            MetalPacking(gemv: .gemvQ6_K, dequantise: .dequantiseQ6_K,
                dequantiseHalf: .dequantiseHalfQ6_K, gather: .gatherQ6_K, weightsPerUnit: 4,
                hasSiblingPlanes: false)
        case .mlxAffine(let bits, let groupSize):
            switch bits {
            // A group must divide into whole four-byte units, which every group
            // size MLX actually writes — 32, 64, 128 — does.
            case 4 where groupSize % 8 == 0:
                MetalPacking(gemv: .gemvMLX4, dequantise: .dequantiseMLX4,
                    dequantiseHalf: .dequantiseHalfMLX4, gather: .gatherMLX4, weightsPerUnit: 8,
                    hasSiblingPlanes: true)
            case 8 where groupSize % 4 == 0:
                MetalPacking(gemv: .gemvMLX8, dequantise: .dequantiseMLX8,
                    dequantiseHalf: .dequantiseHalfMLX8, gather: .gatherMLX8, weightsPerUnit: 4,
                    hasSiblingPlanes: true)
            default: nil
            }
        // Decoded on the CPU only, for now. `nil` here is the documented way to
        // say that: the dispatcher routes these to a backend that unpacks them
        // rather than failing, so the checkpoint runs. A lattice decoder is a
        // dependent load per group of weights — a scattered read into an 8 KiB
        // table, not the contiguous four-byte run the comment above is built
        // around — so the packing that makes the K-quant kernels fast does not
        // carry over and a GPU version is its own piece of work, with its own
        // measurement.
        case .q3_K, .iq2_S, .iq3_XXS, .iq3_S, .iq4_XS: nil
        case .none, .opaque: nil
        }
    }

    /// The schemes these kernels read directly.
    ///
    /// Spelled as a stored set rather than derived by filtering every possible
    /// scheme because ``QuantisationScheme/mlxAffine(bits:groupSize:)`` carries
    /// free integers and so has no finite case list.
    static let supported: Set<QuantisationScheme> = [
        .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q4_K, .q5_K, .q6_K,
        .mlxAffine(bits: 4, groupSize: 32),
        .mlxAffine(bits: 4, groupSize: 64),
        .mlxAffine(bits: 4, groupSize: 128),
        .mlxAffine(bits: 8, groupSize: 32),
        .mlxAffine(bits: 8, groupSize: 64),
        .mlxAffine(bits: 8, groupSize: 128),
        .none(.float16), .none(.float32),
    ]
}
