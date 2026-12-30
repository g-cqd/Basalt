public import Metal

/// Hardware execution tier detected once per `MTLDevice` to select optimal matrix-multiply
/// and tensor-operation shader families without penalising older Apple Silicon chips.
public enum MetalHardwareTier: String, Sendable, Equatable, CaseIterable {
    /// Apple7 / Apple8 (M1, M2): Metal 3.0 `simdgroup_half8x8` + `simdgroup_float8x8` baseline.
    case metal30
    /// Apple9 (M3, M4): Metal 3.1+ native `simdgroup_bfloat8x8` BF16 MMA tiles.
    case metal31BFloat
    /// Apple10+ (M5, M6): Metal 4.0 GPU Neural Accelerators (`NAX` / `MTLTensor` / MPP `matmul2d`).
    case metal40NAX

    /// Detects the highest supported tier for `device`.
    public static func detect(for device: any MTLDevice) -> MetalHardwareTier {
        #if os(macOS) || os(iOS) || os(tvOS) || os(visionOS)
            if device.supportsFamily(.apple10) {
                return .metal40NAX
            }
            if device.supportsFamily(.apple9) {
                return .metal31BFloat
            }
        #endif
        return .metal30
    }

    /// Whether hardware `simdgroup_bfloat8x8` MMA should be preferred over FP16-narrowed BF16 tiles.
    public var supportsNativeBFloatMMA: Bool {
        switch self {
            case .metal30: false
            case .metal31BFloat, .metal40NAX: true
        }
    }

    /// Whether Metal 4 inline `MTLTensor` / MPP `matmul2d` Neural Accelerators are natively present.
    public var supportsMetal4TensorOps: Bool {
        self == .metal40NAX
    }

    /// Recommended maximum prefill chunk width `M` for this hardware tier.
    public var recommendedPrefillTileM: Int {
        switch self {
            case .metal30: 256
            case .metal31BFloat, .metal40NAX: 512
        }
    }
}
