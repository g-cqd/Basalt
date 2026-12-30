extension MetalKernel {
    /// Buffer index a SwiGLU twin reads its up projection's weights from; the gate's are buffer 0, as for every GEMV.
    static let gemvUpWeightBufferIndex = 8

    /// The kernel computing `silu(Wg · x) · (Wu · x)` in one launch where this one computes `W · x`, or `nil`.
    ///
    /// Total over the plain and normalising GEMVs a decode step's gate and up projections actually take — the dense forms and
    /// the `q8_0`, `q4_0`, `q4_K`, `q5_K` and `q6_K` super-block kernels — and `nil` elsewhere, where the plan keeps two GEMVs and the
    /// elementwise gate. A wrong entry here computes the right expression over the wrong decoder, so the parity suite covers
    /// every row of it (`MetalSwiGLUProjectionTests`).
    var swiGLU: MetalKernel? {
        switch self {
            case .gemvFloat32: .gemvFloat32SwiGLU
            case .gemvFloat16: .gemvFloat16SwiGLU
            case .gemvBFloat16: .gemvBFloat16SwiGLU
            case .gemvQ8_0Block: .gemvQ8_0BlockSwiGLU
            case .gemvQ4_0Block: .gemvQ4_0BlockSwiGLU
            case .gemvQ4_KBlock: .gemvQ4_KBlockSwiGLU
            case .gemvQ5_KBlock: .gemvQ5_KBlockSwiGLU
            case .gemvQ6_KBlock: .gemvQ6_KBlockSwiGLU
            case .gemv2Q6_KBlock: .gemv2Q6_KBlockSwiGLU
            case .gemvFloat32Normalising: .gemvFloat32NormalisingSwiGLU
            case .gemvFloat16Normalising: .gemvFloat16NormalisingSwiGLU
            case .gemvBFloat16Normalising: .gemvBFloat16NormalisingSwiGLU
            case .gemvQ8_0BlockNormalising: .gemvQ8_0BlockNormalisingSwiGLU
            case .gemvQ4_0BlockNormalising: .gemvQ4_0BlockNormalisingSwiGLU
            case .gemvQ4_KBlockNormalising: .gemvQ4_KBlockNormalisingSwiGLU
            case .gemvQ5_KBlockNormalising: .gemvQ5_KBlockNormalisingSwiGLU
            case .gemvQ6_KBlockNormalising: .gemvQ6_KBlockNormalisingSwiGLU
            default: nil
        }
    }

    /// Whether this is some GEMV's SwiGLU twin.
    var isSwiGLU: Bool { Self.swiGLUKernels.contains(self) }

    private static let swiGLUKernels: Set<MetalKernel> = Set(MetalKernel.allCases.compactMap(\.swiGLU))
}
