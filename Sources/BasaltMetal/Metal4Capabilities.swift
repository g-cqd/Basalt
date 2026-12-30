public import BasaltCore
public import Metal

/// Runtime Metal 4 / Apple10+ Neural Accelerator (`NAX`) capability report probed safely
/// without breaking Basalt's macOS 15 deployment floor.
public struct Metal4Capabilities: Sendable, Equatable {
    public let hardwareTier: MetalHardwareTier
    public let supportsMTL4CommandBuffer: Bool
    public let supportsInlineTensorOps: Bool
    public let supportsMultiPlaneFP4Tensor: Bool
    public let recommendedPrefillWidth: Int

    public init(
        hardwareTier: MetalHardwareTier,
        supportsMTL4CommandBuffer: Bool,
        supportsInlineTensorOps: Bool,
        supportsMultiPlaneFP4Tensor: Bool,
        recommendedPrefillWidth: Int
    ) {
        self.hardwareTier = hardwareTier
        self.supportsMTL4CommandBuffer = supportsMTL4CommandBuffer
        self.supportsInlineTensorOps = supportsInlineTensorOps
        self.supportsMultiPlaneFP4Tensor = supportsMultiPlaneFP4Tensor
        self.recommendedPrefillWidth = recommendedPrefillWidth
    }

    /// Compact single-line diagnostic summary for telemetry and host apps.
    public var summary: String {
        if supportsMultiPlaneFP4Tensor {
            return
                "\(hardwareTier.rawValue)(prefill=\(recommendedPrefillWidth),nax=\(supportsInlineTensorOps),mxfp4Plane=true)"
        }
        return "\(hardwareTier.rawValue)(prefill=\(recommendedPrefillWidth),nax=\(supportsInlineTensorOps))"
    }

    /// Returns the Metal 4 inline NAX GEMM function name for `dtype` when this hardware tier supports
    /// inline TensorOps (`metal40NAX`), or `nil` on Apple7–9 or unsupported data types.
    public func naxKernelIfAvailable(for dtype: TensorDataType) -> String? {
        guard supportsInlineTensorOps else { return nil }
        switch dtype {
            case .float16: return MetalKernel.gemmNAXFP16.rawValue
            case .bfloat16: return MetalKernel.gemmNAXBF16.rawValue
            default: return nil
        }
    }

    /// Probes `device` and the live OS version to construct an exact capability report.
    public static func detect(for device: any MTLDevice) -> Metal4Capabilities {
        let tier = MetalHardwareTier.detect(for: device)
        let hasMTL4Runtime: Bool
        if #available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *) {
            hasMTL4Runtime = device.supportsFamily(.metal4)
        } else {
            hasMTL4Runtime = false
        }
        let hasOS27: Bool
        if #available(macOS 27.0, iOS 27.0, tvOS 27.0, visionOS 27.0, *) {
            hasOS27 = true
        } else {
            hasOS27 = false
        }
        return Self.forTier(tier, hasMTL4Runtime: hasMTL4Runtime, hasOS27: hasOS27)
    }

    /// Pure deterministic capability constructor for testing every hardware tier & OS combination.
    public static func forTier(
        _ tier: MetalHardwareTier,
        hasMTL4Runtime: Bool,
        hasOS27: Bool
    ) -> Metal4Capabilities {
        let inlineNAX = tier == .metal40NAX
        let multiPlaneFP4 = inlineNAX && hasOS27
        let prefillWidth = inlineNAX ? 1024 : 512
        return Metal4Capabilities(
            hardwareTier: tier,
            supportsMTL4CommandBuffer: hasMTL4Runtime && inlineNAX,
            supportsInlineTensorOps: inlineNAX,
            supportsMultiPlaneFP4Tensor: multiPlaneFP4,
            recommendedPrefillWidth: prefillWidth)
    }
}

extension MetalBackend {
    /// Metal 4 / NAX capability report for this GPU backend.
    public var metal4Capabilities: Metal4Capabilities {
        Metal4Capabilities.detect(for: context.device)
    }

    /// Returns `true` only when BOTH the GPU supports Metal 4 inline NAX TensorOps AND the compiled
    /// `MTLLibrary` ships the corresponding NAX GEMM function for `dtype`.
    public func canDispatchNAXGemm(for dtype: TensorDataType) -> Bool {
        let caps = metal4Capabilities
        guard caps.supportsInlineTensorOps,
            let kernelName = caps.naxKernelIfAvailable(for: dtype)
        else { return false }
        return context.library.makeFunction(name: kernelName) != nil
    }
}
