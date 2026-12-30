/// Tiled GEMM kernel family selection (`Tiled.metal`) keyed by activation and weight precision,
/// alignment (`wide` vs `narrow`), exact tile padding (`exact`), and optional SiLU-gated epilogue.
enum TiledGEMM: Sendable {
    /// fp16 activations against fp16 weights.
    case float16
    /// fp32 throughout.
    case float32
    /// fp16 weights against fp32 activations.
    case float16Weights
    /// fp16 weights against an activation already narrowed to half.
    case float16Activation
    /// fp16 weights against fp32 activations, both staged as fp32: nothing is rounded but the weights' own half precision.
    case float16WeightsFloatStaging
    /// Zero-copy bfloat16 weights against fp32 activations (half staging for Apple7/8).
    case bfloat16Weights
    /// Native Metal 3.1+ bfloat16 weights against fp32 activations (`simdgroup_bfloat8x8` tiles on Apple9+).
    case bfloat16NativeWeights
    /// Zero-copy bfloat16 weights against an activation already narrowed to half.
    case bfloat16Activation
    /// Zero-copy bfloat16 weights against fp32 activations, staged as fp32.
    case bfloat16WeightsFloatStaging

    /// Bytes the weight side's vector load must start on.
    private var weightVectorBytes: Int {
        switch self {
            case .float32: 16  // float4
            case .float16, .float16Weights, .float16Activation, .float16WeightsFloatStaging,
                .bfloat16Weights, .bfloat16NativeWeights, .bfloat16Activation,
                .bfloat16WeightsFloatStaging:
                8  // half4 / bfloat4
        }
    }

    /// The unchecked twin and its reduction block size, where one exists.
    private var exact: (kernel: MetalKernel, reductionBlock: Int)? {
        switch self {
            case .float16Weights: (.gemmFloat16WeightsExact, 32)
            case .float16Activation: (.gemmFloat16ActivationExact, 32)
            case .bfloat16Weights: (.gemmBFloat16WeightsExact, 32)
            case .bfloat16NativeWeights: (.gemmBFloat16NativeFloat32Exact, 32)
            case .bfloat16Activation: (.gemmBFloat16ActivationExact, 32)
            case .float16, .float32, .float16WeightsFloatStaging, .bfloat16WeightsFloatStaging: nil
        }
    }

    /// Every family the graph fusion can reach must answer here — nil would silently hand back an ungated kernel and drop the gate, a fluent wrong answer rather than a failure.
    private var gated: (wide: MetalKernel, narrow: MetalKernel, exact: MetalKernel?)? {
        switch self {
            case .float16Weights:
                (.gemmFloat16WeightsGated, .gemmFloat16WeightsNarrowGated, .gemmFloat16WeightsExactGated)
            case .float16Activation:
                (.gemmFloat16ActivationGated, .gemmFloat16ActivationNarrowGated, .gemmFloat16ActivationExactGated)
            case .bfloat16Weights:
                (.gemmBFloat16WeightsGated, .gemmBFloat16WeightsNarrowGated, .gemmBFloat16WeightsExactGated)
            case .bfloat16NativeWeights:
                (
                    .gemmBFloat16NativeFloat32Gated, .gemmBFloat16NativeFloat32NarrowGated,
                    .gemmBFloat16NativeFloat32ExactGated
                )
            case .bfloat16Activation:
                (.gemmBFloat16ActivationGated, .gemmBFloat16ActivationNarrowGated, .gemmBFloat16ActivationExactGated)
            case .float32: (.gemmFloat32Gated, .gemmFloat32NarrowGated, nil)
            case .float16, .float16WeightsFloatStaging, .bfloat16WeightsFloatStaging: nil
        }
    }

    var hasGatedTwin: Bool { gated != nil }

    /// Wide staging needs inner % 4 == 0 and weight-offset alignment; the unchecked (tile-exact) kernel additionally needs rows/columns aligned to tileEdge.
    func kernel(
        inner: Int, weightOffset: Int, rows: Int, columns: Int, gating: Bool = false
    ) -> MetalKernel {
        let wide = inner % 4 == 0 && weightOffset % weightVectorBytes == 0
        let unchecked =
            wide && rows % MetalKernel.tileEdge == 0 && columns % MetalKernel.tileEdge == 0
        if gating, let gated {
            if unchecked, let exact, let uncheckedGate = gated.exact,
                inner % exact.reductionBlock == 0
            {
                return uncheckedGate
            }
            return wide ? gated.wide : gated.narrow
        }
        if unchecked, let exact, inner % exact.reductionBlock == 0 { return exact.kernel }
        switch self {
            case .float16: return wide ? .gemmFloat16 : .gemmFloat16Narrow
            case .float32: return wide ? .gemmFloat32 : .gemmFloat32Narrow
            case .float16Weights: return wide ? .gemmFloat16Weights : .gemmFloat16WeightsNarrow
            case .float16WeightsFloatStaging:
                return wide ? .gemmFloat16WeightsFloatStaging : .gemmFloat16WeightsFloatStagingNarrow
            case .float16Activation:
                return wide ? .gemmFloat16Activation : .gemmFloat16ActivationNarrow
            case .bfloat16Weights: return wide ? .gemmBFloat16Weights : .gemmBFloat16WeightsNarrow
            case .bfloat16NativeWeights:
                return wide ? .gemmBFloat16NativeFloat32 : .gemmBFloat16NativeFloat32Narrow
            case .bfloat16WeightsFloatStaging:
                return wide ? .gemmBFloat16WeightsFloatStaging : .gemmBFloat16WeightsFloatStagingNarrow
            case .bfloat16Activation:
                return wide ? .gemmBFloat16Activation : .gemmBFloat16ActivationNarrow
        }
    }

    var readsHalfActivation: Bool {
        self == .float16 || self == .float16Activation || self == .bfloat16Activation
    }
}
