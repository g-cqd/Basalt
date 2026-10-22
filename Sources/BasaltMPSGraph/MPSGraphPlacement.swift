import Foundation
import MetalPerformanceShadersGraph
import ObjectiveC

public enum MPSGraphPlacement: Sendable, Hashable, CaseIterable {
    case automatic

    case gpu

    case gpuOrNeuralEngine

    case gpuOrCPU

    case any

    var mask: UInt64? {
        switch self {
            case .automatic: nil
            case .gpu: 1
            case .gpuOrNeuralEngine: 3
            case .gpuOrCPU: 5
            case .any: 7
        }
    }

    static let key = "allowedComputeDevices"

    /// Checked via the Objective-C runtime rather than by writing the key and hoping: an absent property would raise an uncatchable `NSUnknownKeyException` instead of falling back, so the private surface is read before it is ever written.
    public static var isSupported: Bool {
        unsafe class_getProperty(MPSGraphCompilationDescriptor.self, key) != nil
    }

    /// Returns `nil` when a mask is wanted and the property is absent, so a caller that asked for GPU-only placement is told it cannot be had rather than silently getting the default routing.
    func descriptor() -> MPSGraphCompilationDescriptor? {
        let descriptor = MPSGraphCompilationDescriptor()
        guard let mask else { return descriptor }
        guard Self.isSupported else { return nil }
        descriptor.setValue(NSNumber(value: mask), forKey: Self.key)
        return descriptor
    }

    var calibrationIdentifier: String {
        self == .automatic ? "ane.mpsgraph" : "gpu.mpsgraph"
    }
}
