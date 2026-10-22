import Synchronization

extension MetalKernel {
    /// Buffer index a normalising GEMV's gain row is bound at; plain twins don't declare it.
    static let gemvGainBufferIndex = 7

    /// Gain is always bound (falling back to the activation buffer when unused) so the kernel can load it unconditionally — an unbound declared buffer fails Metal's validation layer.
    var placeholderBufferIndices: [Int] {
        normalisesItsActivation
            ? Self.gemvPlaceholderBufferIndices + [Self.gemvGainBufferIndex]
            : Self.gemvPlaceholderBufferIndices
    }

    /// Twin lookup table — a wrong entry decodes correctly into the wrong output rather than failing.
    var normalising: MetalKernel? {
        switch self {
            case .gemvQ4_0: .gemvQ4_0Normalising
            case .gemvQ4_1: .gemvQ4_1Normalising
            case .gemvQ5_0: .gemvQ5_0Normalising
            case .gemvQ5_1: .gemvQ5_1Normalising
            case .gemvQ8_0: .gemvQ8_0Normalising
            case .gemvQ2_K: .gemvQ2_KNormalising
            case .gemvQ3_K: .gemvQ3_KNormalising
            case .gemvQ4_K: .gemvQ4_KNormalising
            case .gemvQ4_KBlock: .gemvQ4_KBlockNormalising
            case .gemvQ5_K: .gemvQ5_KNormalising
            case .gemvQ6_K: .gemvQ6_KNormalising
            case .gemvQ6_KBlock: .gemvQ6_KBlockNormalising
            case .gemvMLX4: .gemvMLX4Normalising
            case .gemvMLX4OneRow: .gemvMLX4OneRowNormalising
            case .gemvMLX8: .gemvMLX8Normalising
            case .gemvFloat16: .gemvFloat16Normalising
            case .gemvFloat32: .gemvFloat32Normalising
            default: nil
        }
    }

    var normalisingFoldPays: Bool {
        switch self {
            case .gemvQ4_0, .gemvQ4_1, .gemvQ5_0, .gemvQ5_1, .gemvQ4_K,
                .gemvQ5_K, .gemvMLX4, .gemvMLX4OneRow:
                false
            // The refusal was priced against the per-unit kernel; the super-block
            // form changed the trade, so the question is put to a compiled region
            // through this knob rather than settled by the old number.
            case .gemvQ4_KBlock: Self.q4KBlockFoldPays
            default: true
        }
    }

    /// Task-local so both fold arms can be built and raced in one process,
    /// like `mlxFourBitRowsPerSimdgroup`, without one arm leaking into a concurrent compile.
    @TaskLocal static var q4KBlockFoldPays = false

    var normalisesItsActivation: Bool {
        Self.normalisingKernels.contains(self)
    }

    /// Must include staged forms too — omitting one leaves buffer 7 unbound, which Metal defines as undefined, not zero.
    private static let normalisingKernels: Set<MetalKernel> = Set(
        MetalKernel.allCases.compactMap(\.normalising)
            + MetalKernel.allCases.compactMap(\.stagedNormalising))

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
