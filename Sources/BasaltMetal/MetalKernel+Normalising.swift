import Synchronization

extension MetalKernel {
    /// Buffer index a normalising GEMV's gain row is bound at; plain twins don't declare it.
    static let gemvGainBufferIndex = 7

    /// Gain is always bound (falling back to the activation buffer when unused) so the kernel can load it unconditionally — an unbound declared buffer fails Metal's validation layer.
    /// A SwiGLU twin declares no residual; its up weights at index 8 take that place in the list.
    var placeholderBufferIndices: [Int] {
        let beyond = isSwiGLU ? [Self.gemvUpWeightBufferIndex] : Self.gemvPlaceholderBufferIndices
        return normalisesItsActivation ? beyond + [Self.gemvGainBufferIndex] : beyond
    }

    /// Twin lookup table — a wrong entry decodes correctly into the wrong output rather than failing.
    var normalising: MetalKernel? {
        switch self {
            case .gemvQ4_0: .gemvQ4_0Normalising
            case .gemvQ4_0Block: .gemvQ4_0BlockNormalising
            case .gemvQ4_1: .gemvQ4_1Normalising
            case .gemvQ5_0: .gemvQ5_0Normalising
            case .gemvQ5_1: .gemvQ5_1Normalising
            case .gemvQ8_0: .gemvQ8_0Normalising
            case .gemvQ8_0Block: .gemvQ8_0BlockNormalising
            case .gemvQ2_K: .gemvQ2_KNormalising
            case .gemvQ3_K: .gemvQ3_KNormalising
            case .gemvQ4_K: .gemvQ4_KNormalising
            case .gemvQ4_KBlock: .gemvQ4_KBlockNormalising
            case .gemvQ5_K: .gemvQ5_KNormalising
            case .gemvQ5_KBlock: .gemvQ5_KBlockNormalising
            case .gemvQ6_K: .gemvQ6_KNormalising
            case .gemvQ6_KBlock: .gemvQ6_KBlockNormalising
            case .gemvIQ4_NL: .gemvIQ4_NLNormalising
            case .gemvIQ4_XS: .gemvIQ4_XSNormalising
            case .gemvMXFP4: .gemvMXFP4Normalising
            case .gemvNVFP4: .gemvNVFP4Normalising
            case .gemvTQ1_0: .gemvTQ1_0Normalising
            case .gemvTQ2_0: .gemvTQ2_0Normalising
            case .gemvMLX4: .gemvMLX4Normalising
            case .gemvMLX4OneRow: .gemvMLX4OneRowNormalising
            case .gemvMLX8: .gemvMLX8Normalising
            case .gemvFloat16: .gemvFloat16Normalising
            case .gemvBFloat16: .gemvBFloat16Normalising
            case .gemvFloat32: .gemvFloat32Normalising
            default: nil
        }
    }

    /// `rows`: the projection's output rows. Every threadgroup of a normalising GEMV recomputes the normalisation it folds, so the cost of the fold grows with how many there are.
    func normalisingFoldPays(rows: Int) -> Bool {
        switch self {
            case .gemvQ4_0, .gemvQ4_0Block, .gemvQ4_1, .gemvQ5_0, .gemvQ5_1, .gemvQ4_K,
                .gemvQ5_K, .gemvQ5_KBlock, .gemvMLX4, .gemvMLX4OneRow:
                false
            // The refusal was priced against the per-unit kernel; the super-block
            // form changed the trade, so the question is put to a compiled region
            // through this knob rather than settled by the old number.
            case .gemvQ4_KBlock: Self.q4KBlockFoldPays
            case .gemvQ6_KBlock: Self.q6KBlockFoldPays && rows <= Self.q6KBlockFoldRowLimit
            default: true
        }
    }

    /// Task-local so both fold arms can be built and raced in one process,
    /// like `mlxFourBitRowsPerSimdgroup`, without one arm leaking into a concurrent compile.
    @TaskLocal static var q4KBlockFoldPays = false

    /// The same question for the Q6_K super-block form, which the output head of a large-vocabulary model reads. Measured on Qwen3.5-2B Q4_K_M (248,320 output rows, the head alone a quarter of a decode step): folded 15.22 ms, unfolded 13.46 ms, raced pass by pass in one process on 26B5112a at load 2.4 (about 3.8% apart for two arms of the same plan, so the sign is solid and the size is not). It is the number of threadgroups, not the kernel, that costs: a layer's projection has a few hundred, the head fifteen thousand, each recomputing the normalisation. A task-local like the others, carried onto the compile thread by `MetalPlanKnobs`.
    @TaskLocal static var q6KBlockFoldPays = true

    /// Past this many output rows a Q6_K projection is not given a folded normalisation.
    static let q6KBlockFoldRowLimit = 32768

    var normalisesItsActivation: Bool {
        Self.normalisingKernels.contains(self)
    }

    /// Must include staged forms too — omitting one leaves buffer 7 unbound, which Metal defines as undefined, not zero.
    private static let normalisingKernels: Set<MetalKernel> = Set(
        MetalKernel.allCases.compactMap(\.normalising)
            + MetalKernel.allCases.compactMap(\.stagedNormalising)
            + MetalKernel.allCases.compactMap(\.normalising).compactMap(\.swiGLU))

    /// Staged twin lookup table — a wrong entry decodes into the wrong output rather than failing.
    var stagedNormalising: MetalKernel? {
        switch self {
            case .gemvQ4_0Normalising: .gemvQ4_0Staged
            case .gemvQ4_1Normalising: .gemvQ4_1Staged
            case .gemvQ5_0Normalising: .gemvQ5_0Staged
            case .gemvQ5_1Normalising: .gemvQ5_1Staged
            case .gemvQ4_KNormalising: .gemvQ4_KStaged
            case .gemvQ5_KNormalising: .gemvQ5_KStaged
            case .gemvQ6_KNormalising: .gemvQ6_KStaged
            default: nil
        }
    }

    /// Threadgroup-memory kernels need their dynamic length set before dispatch.
    var stagesItsActivation: Bool { Self.stagedKernels.contains(self) }

    private static let stagedKernels: Set<MetalKernel> = Set(
        MetalKernel.allCases.compactMap(\.stagedNormalising))

    /// 6 KB: the last threadgroup-memory width where every packing measured at or above parity; an occupancy limit, not a correctness one.
    static let stagedNormalisingByteLimit = 6144
}
