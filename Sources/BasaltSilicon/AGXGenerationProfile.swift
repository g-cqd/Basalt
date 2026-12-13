/// Hardware and ISA profile across Apple Silicon GPU generations (M1 G13 through M5 G17),
/// synthesising hardware-verified findings from Dougall Johnson's `applegpu` (AGX2 G13/G14),
/// Basalt's own M1/M2 Pro/M3 probes (`docs/domain/agx/0005..0018`), and AGXForge (G17 / AGX3).
public struct AGXGenerationProfile: Sendable, Equatable {
    public let generation: String
    public let isa: AGXISA
    /// SIMD execution width (always 32 lanes across G13–G17).
    public let simdWidth: Int
    /// Maximum 32-bit architectural GPRs per thread (`r0..r127` on AGX2; `GPR32` 144 / `GPR16` 288 on AGX3).
    public let maxGPR32: Int
    /// Whether the architecture uses Dynamic Caching (on-chip register + threadgroup unified pool).
    public let hasDynamicCaching: Bool
    /// Whether dedicated hardware raytracing instructions (`0x5f`) are present.
    public let hasHardwareRaytracing: Bool
    /// Whether Neural Accelerator (`mpp::tensor_ops::matmul2d`, 16×16 per-SIMD tensor MMA) is present.
    public let hasNeuralAccelerator: Bool
    /// Native matrix multiply instruction form.
    public let matrixUnitSummary: String
    /// Instruction byte-length range.
    public let instructionByteRange: ClosedRange<Int>
    /// Whether `metal-tt` emits byte-identical machine code with M1 (`g13g`).
    public let binaryIdenticalToM1: Bool

    /// Known profiles for Apple M1 (G13), M2 (G14), M3 (G15), M4 (G16), and M5 (G17).
    public static let m1 = AGXGenerationProfile(
        generation: "M1 (G13)",
        isa: .agx2,
        simdWidth: 32,
        maxGPR32: 128,
        hasDynamicCaching: false,
        hasHardwareRaytracing: false,
        hasNeuralAccelerator: false,
        matrixUnitSummary: "8×8 simdgroup_matrix (simd_matrix_fmadd16/32, 0x6f, 8 B)",
        instructionByteRange: 2 ... 12,
        binaryIdenticalToM1: true)

    public static let m2 = AGXGenerationProfile(
        generation: "M2 (G14)",
        isa: .agx2,
        simdWidth: 32,
        maxGPR32: 128,
        hasDynamicCaching: false,
        hasHardwareRaytracing: false,
        hasNeuralAccelerator: false,
        matrixUnitSummary: "8×8 simdgroup_matrix (simd_matrix_fmadd16/32, 0x6f, 8 B; byte-identical to G13)",
        instructionByteRange: 2 ... 12,
        binaryIdenticalToM1: true)

    public static let m3 = AGXGenerationProfile(
        generation: "M3 (G15)",
        isa: .agx3,
        simdWidth: 32,
        maxGPR32: 144,
        hasDynamicCaching: true,
        hasHardwareRaytracing: true,
        hasNeuralAccelerator: false,
        matrixUnitSummary: "8×8 simdgroup_matrix (0xcf, 12 B) + Dynamic Caching + HW RT (0x5f, 14 B)",
        instructionByteRange: 2 ... 16,
        binaryIdenticalToM1: false)

    public static let m4 = AGXGenerationProfile(
        generation: "M4 (G16)",
        isa: .agx3,
        simdWidth: 32,
        maxGPR32: 144,
        hasDynamicCaching: true,
        hasHardwareRaytracing: true,
        hasNeuralAccelerator: false,
        matrixUnitSummary: "8×8 simdgroup_matrix (AGX3) + Dynamic Caching + 2× HW RT",
        instructionByteRange: 2 ... 16,
        binaryIdenticalToM1: false)

    public static let m5 = AGXGenerationProfile(
        generation: "M5 (G17)",
        isa: .agx3,
        simdWidth: 32,
        maxGPR32: 144,
        hasDynamicCaching: true,
        hasHardwareRaytracing: true,
        hasNeuralAccelerator: true,
        matrixUnitSummary:
            "16×16 Neural Accelerator tensor MMA (mpp::tensor_ops::matmul2d) + AGX3-RevC (8B ld/st, 27 51 barrier)",
        instructionByteRange: 2 ... 22,
        binaryIdenticalToM1: false)

    public static let m6 = AGXGenerationProfile(
        generation: "M6 (G18 / G19p)",
        isa: .agx3,
        simdWidth: 32,
        maxGPR32: 144,
        hasDynamicCaching: true,
        hasHardwareRaytracing: true,
        hasNeuralAccelerator: true,
        matrixUnitSummary:
            "Neural Accelerator tensor MMA + AGX3-RevD (fixed-8B e5/ed/a5/f5 FP32 ALU, 08 00 nop, 08 04 stop)",
        instructionByteRange: 2 ... 22,
        binaryIdenticalToM1: false)

    /// Resolves a profile from an `AGXArchitecture` (handling `g15p` A16 = AGX2 and `g18`/`g19p` = M6).
    public static func forArchitecture(_ architecture: AGXArchitecture) -> AGXGenerationProfile? {
        if architecture.name == "applegpu_g15p" { return .m2 }
        if architecture.name.contains("g13") { return .m1 }
        if architecture.name.contains("g14") { return .m2 }
        if architecture.name.contains("g15") { return .m3 }
        if architecture.name.contains("g16") { return .m4 }
        if architecture.name.contains("g17") || architecture.name == "applegpu_g18p" { return .m5 }
        if architecture.name.contains("g18") || architecture.name.contains("g19") { return .m6 }
        return nil
    }
}
