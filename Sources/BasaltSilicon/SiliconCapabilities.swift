import CBasaltAMX
import CBasaltANE
import Foundation
public import Metal

/// Runtime-verified Apple Silicon hardware capabilities probed directly from the host OS and
/// execution units — never guessed from chip names or marketing labels (ADR-0002).
public struct SiliconCapabilities: Sendable, Equatable {
    /// Host GPU instruction-set generation (`agx2` on M1/M2, `agx3` on M3+).
    public enum GPUArchitecture: String, Sendable, Equatable {
        case agx2
        case agx3
        case unknown
    }

    /// Host Apple Neural Engine generation probed via `_ANEDeviceInfo` (`h13g..h18g`).
    public enum ANEArchitecture: Int32, Sendable, Equatable {
        case h13g = 4
        case h14g = 5
        case h15g = 6
        case h16g = 7
        case h17g = 9
        case h18 = 10
        case h18g = 11

        /// Whether Basalt's in-process NEON dense HWX compiler emits binaries directly for this generation.
        public var supportsNativeDenseNEONEmit: Bool { self == .h14g || self == .h15g }

        /// Whether this generation uses the `0x0b` dual-page `__TEXT,__text` + `__RUNTIME` HWX layout (M6/A20).
        public var isDualPageHWX: Bool { self == .h18g }
    }

    /// Metal device name (e.g. `"Apple M2 Pro"`, `"Apple M3"`), or `nil` if no Metal device exists.
    public let gpuName: String?

    /// GPU instruction-set family inferred from Metal family capabilities (`apple9+` = AGX3).
    public let gpuArchitecture: GPUArchitecture

    /// Whether the GPU supports Metal raytracing (`MTLDevice.supportsRaytracing`).
    public let supportsMetalRaytracing: Bool

    /// Whether the GPU has hardware raytracing intersection units (AGX3 / Apple9+, M3+).
    /// On AGX2 (M1/M2), `supportsMetalRaytracing` is true via software BVH traversal in compute shaders.
    public let hasHardwareRaytracing: Bool

    /// Whether the Apple Neural Engine private framework and hardware device are available.
    public let hasANE: Bool

    /// Host ANE microarchitecture supported by the native NEON HWX compiler, or `nil`.
    public let aneArchitecture: ANEArchitecture?

    /// Whether `aned` permits direct precompiled HWX loading (`kANEFModelPreCompiled` + mask `0x7f`).
    /// True on verified M2 (`h14s`) and M3 (`h15g`) builds; false on M1 (`h13g` 26C5035r).
    public let supportsPrecompiledHWX: Bool

    /// Whether the CPU AMX coprocessor responds to probes.
    public let hasAMX: Bool

    /// Whether AMX supports native BF16 × BF16 -> FP32 `matfp` (mode 1; M2/M3+, absent on M1).
    public let hasAMXBF16: Bool

    /// Whether AMX supports hardware `genlut` (op 22, modes 12/13; M1, M2, and M3).
    public let hasAMXGenLUT: Bool

    /// Probes the host Apple Silicon device once and returns verified hardware capabilities.
    public static func probe(device: (any MTLDevice)? = MTLCreateSystemDefaultDevice()) -> Self {
        let gpuArch: GPUArchitecture
        let hwRT: Bool
        if let dev = device {
            if dev.supportsFamily(.apple9) {
                gpuArch = .agx3
                hwRT = true
            } else if dev.supportsFamily(.apple7) {
                gpuArch = .agx2
                hwRT = false
            } else {
                gpuArch = .unknown
                hwRT = false
            }
        } else {
            gpuArch = .unknown
            hwRT = false
        }

        let hasANE = basalt_ane_probe() == 0
        let aneArch = ANEArchitecture(rawValue: basalt_ane_hwx_host_arch())
        let precompiled = hasANE && (basalt_ane_hwx_precompiled_supported() != 0)

        return Self(
            gpuName: device?.name,
            gpuArchitecture: gpuArch,
            supportsMetalRaytracing: device?.supportsRaytracing ?? false,
            hasHardwareRaytracing: hwRT,
            hasANE: hasANE,
            aneArchitecture: aneArch,
            supportsPrecompiledHWX: precompiled,
            hasAMX: camx_available(),
            hasAMXBF16: camx_has_bf16(),
            hasAMXGenLUT: camx_has_genlut()
        )
    }
}
