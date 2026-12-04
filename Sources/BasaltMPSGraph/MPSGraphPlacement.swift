import Abysm
import Foundation
import MetalPerformanceShadersGraph

public enum MPSGraphPlacement: Sendable, Hashable, CaseIterable {
    case automatic

    case gpu

    case gpuOrNeuralEngine

    case gpuOrCPU

    case any

    var mask: UInt? {
        switch self {
            case .automatic: nil
            case .gpu: 1
            case .gpuOrNeuralEngine: 3
            case .gpuOrCPU: 5
            case .any: 7
        }
    }

    static let key = "allowedComputeDevices"
    static let setterSelector = "setAllowedComputeDevices:"

    /// Verified once through `Abysm` (`RuntimeClass.action` checks the runtime signature `v@:Q` and records
    /// the resolution in `RuntimeAccess.resolutions` as an ADR-0002 drift canary). Never relies on unchecked
    /// KVC or unverified `objc_msgSend`.
    private static let setAllowedComputeDevices: RuntimeAction<UInt>? = {
        guard let cls = try? RuntimeClass("MPSGraphCompilationDescriptor") else { return nil }
        return try? cls.action(setterSelector, kind: .instance, as: ((UInt) -> Void).self)
    }()

    /// Verified once through `Abysm` so callers can read back the runtime mask under strict signature checking.
    private static let getAllowedComputeDevices: RuntimeMethod<UInt>? = {
        guard let cls = try? RuntimeClass("MPSGraphCompilationDescriptor") else { return nil }
        return try? cls.method(key, kind: .instance, as: (() -> UInt).self)
    }()

    /// Checked via `Abysm` against the Objective-C runtime's live method signature (`v@:Q`) rather than
    /// writing through KVC and hoping: a renamed property or changed type encoding returns `false` and is
    /// logged once in `RuntimeAccess.resolutions`.
    public static var isSupported: Bool {
        setAllowedComputeDevices != nil
    }

    /// Returns `nil` when a mask is wanted and the verified selector is absent, so a caller that asked for
    /// GPU-only placement is told it cannot be had rather than silently getting the default routing.
    func descriptor() -> MPSGraphCompilationDescriptor? {
        let descriptor = MPSGraphCompilationDescriptor()
        guard let mask else { return descriptor }
        guard let setter = Self.setAllowedComputeDevices else { return nil }
        guard (try? setter(on: descriptor, mask)) != nil else { return nil }
        return descriptor
    }

    /// Reads the `allowedComputeDevices` bitmask back from `descriptor` via Abysm's verified getter (`Q@:`).
    static func currentMask(of descriptor: MPSGraphCompilationDescriptor) -> UInt? {
        guard let getter = Self.getAllowedComputeDevices else { return nil }
        return try? getter(on: descriptor)
    }

    var calibrationIdentifier: String {
        self == .automatic ? "ane.mpsgraph" : "gpu.mpsgraph"
    }
}
