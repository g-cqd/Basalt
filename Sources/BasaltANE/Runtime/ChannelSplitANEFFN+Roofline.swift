import AemiKernel
public import BasaltCore
import Foundation
public import Metal

extension ChannelSplitANEFFN {
    /// M1–M6 chip-aware roofline ANE channel share (`0.0 ... 0.75`):
    /// - Returns `0.0` when `sequenceLength < 4` (serial decode is DRAM-bound; AGX GPU wins outright).
    /// - M1/M2 Base & Pro: `0.625`; M1/M2 Max/Ultra: `0.45`.
    /// - M3/M4 Base & Pro: `0.50`; M3/M4 Max: `0.35`; M3/M4 Ultra: `0.25`.
    /// - M5/M6 (Neural Accelerators in AGX GPU): `0.25` Base/Pro, `0.18` Max/Ultra.
    public static func aneShare(
        chipGeneration: Int,
        tier: SiliconTier,
        sequenceLength: Int
    ) -> Double {
        guard sequenceLength >= ANEFullTransformer.minimumDecodeSequenceWidth else { return 0.0 }
        switch chipGeneration {
            case ...2:
                switch tier {
                    case .base, .pro: return 0.625
                    case .max, .ultra: return 0.45
                }
            case 3, 4:
                switch tier {
                    case .base, .pro: return 0.50
                    case .max: return 0.35
                    case .ultra: return 0.25
                }
            default:
                switch tier {
                    case .base, .pro: return 0.25
                    case .max, .ultra: return 0.18
                }
        }
    }

    /// Infers `(chipGeneration, tier)` for the live host from `ANEArchitecture.host()` and `MTLDevice.name`.
    public static func hostRooflineShare(
        device: any MTLDevice,
        sequenceLength: Int
    ) -> Double {
        let lower = device.name.lowercased()
        let tier: SiliconTier =
            if lower.contains("ultra") {
                .ultra
            } else if lower.contains("max") {
                .max
            } else if lower.contains("pro") {
                .pro
            } else {
                .base
            }
        let gen: Int =
            switch ANEArchitecture.host() {
                case .h13g: 1
                case .h14g: 2
                case .h15g: 3
                case .h16g: 4
                case .h17g: 5
                case .h18, .h18g: 6
                case nil: 3
            }
        return aneShare(chipGeneration: gen, tier: tier, sequenceLength: sequenceLength)
    }

    /// Aligns `aneShare` onto 32-channel ANE tile boundaries inside `(0, totalF)` (clamped to `[0.10, 0.90]`
    /// when a split is requested). Returns `(gpuChannels, aneChannels)` summing exactly to `totalF`.
    public static func resolveChannelCounts(
        totalIntermediate totalF: Int,
        aneShare: Double
    ) -> (gpuChannels: Int, aneChannels: Int) {
        guard totalF >= 64, aneShare > 0.0 else { return (totalF, 0) }
        let clamped = Swift.max(0.10, Swift.min(0.90, aneShare))
        let rawAne = Int((Double(totalF) * clamped).rounded())
        let aneC = Swift.min(totalF - 32, Swift.max(32, (rawAne / 32) * 32))
        let gpuC = totalF - aneC
        guard aneC > 0, gpuC > 0 else { return (totalF, 0) }
        return (gpuC, aneC)
    }

    /// Pads `[width, tokens]` row-major FP32 to `[width, paddedTokens]` (`paddedTokens >= 4`) before
    /// ANE dispatch so M5 / macOS 27 never hits fatal IOKit `0xe00002c2`.
    static func padRowMajorInput(
        _ floats: [Float], width: Int, tokens: Int, paddedTokens: Int
    ) -> [Float] {
        guard paddedTokens > tokens else { return floats }
        var padded = [Float](repeating: 0, count: width * paddedTokens)
        let validCount = width * tokens
        for i in 0 ..< validCount { padded[i] = floats[i] }
        return padded
    }

    static func cpuRMSNorm(
        input: TensorView, gain: TensorView, epsilon: Float,
        width: Int, tokens: Int, into output: inout MutableTensor
    ) throws(EngineError) {
        let src = try input.materialisedFloat32()
        let g = try gain.materialisedFloat32()
        output.withMutableSpan(of: Float.self) { dst in
            for t in 0 ..< tokens {
                let base = t * width
                var sumSq: Float = 0
                for c in 0 ..< width {
                    let v = src[base + c]
                    sumSq += v * v
                }
                let inv = 1.0 / (sumSq / Float(width) + epsilon).squareRoot()
                for c in 0 ..< width { dst[base + c] = src[base + c] * inv * g[c] }
            }
        }
    }

    static func cpuGatedActivation(
        up: MutableTensor, gate: MutableTensor, kind: ActivationFunction,
        into output: inout MutableTensor
    ) throws(EngineError) {
        let u = try up.toFloat32Array()
        let g = try gate.toFloat32Array()
        let sqrt2OverPi = (2.0 / Float.pi).squareRoot()
        output.withMutableSpan(of: Float.self) { dst in
            for i in u.indices {
                let x = g[i]
                let act: Float =
                    switch kind {
                        case .silu: x / (1.0 + Foundation.exp(-x))
                        case .gelu: 0.5 * x * (1.0 + Foundation.erff(x * 0.70710678))
                        case .geluTanh:
                            0.5 * x * (1.0 + Foundation.tanhf(sqrt2OverPi * (x + 0.044715 * x * x * x)))
                    }
                dst[i] = act * u[i]
            }
        }
    }

    static func makeFloat16View(
        name: String, shape dims: [Int], floats: [Float]
    ) throws(EngineError) -> TensorView {
        var tensor = MutableTensor(dataType: .float16, shape: try TensorShape(dims))
        tensor.withMutableSpan(of: Float16.self) { dst in
            for i in floats.indices { dst[i] = Float16(floats[i]) }
        }
        return try tensor.view(named: name)
    }
}

/// Multi-layer channel-split GPU + ANE feed-forward offload conforming to `PrefillFeedForwardOffload`.
public final class ChannelSplitMultiLayerPrefillOffload: PrefillFeedForwardOffload, Sendable {
    public let tokenCount: Int
    public let offloadedLayers: Set<Int>
    private let stages: [Int: ChannelSplitANEFFN]
    private let gpuBackend: any ComputeBackend

    private init(
        tokenCount: Int,
        stages: [Int: ChannelSplitANEFFN],
        gpuBackend: any ComputeBackend
    ) {
        self.tokenCount = tokenCount
        self.stages = stages
        self.offloadedLayers = Set(stages.keys)
        self.gpuBackend = gpuBackend
    }

    public static func compile(
        weights: ModelWeights,
        layerRange: Range<Int>,
        tokens: Int,
        aneShare: Double? = nil,
        ane: ANEGraphBackend,
        gpuBackend: any ComputeBackend,
        device: any MTLDevice,
        deadlineSeconds: Double = 1.5
    ) async throws(EngineError) -> ChannelSplitMultiLayerPrefillOffload {
        let stages = try await ANEFeedForwardStage.compileLayerMap(layerRange) { (idx) async throws(EngineError) in
            try await ChannelSplitANEFFN.compile(
                layer: idx, weights: weights, tokens: tokens, aneShare: aneShare,
                ane: ane, device: device, deadlineSeconds: deadlineSeconds)
        }
        return ChannelSplitMultiLayerPrefillOffload(
            tokenCount: tokens, stages: stages, gpuBackend: gpuBackend)
    }

    public func executeFeedForward(
        layer: Int, afterAttention: TensorView
    ) throws(EngineError) -> MutableTensor? {
        try stages[layer]?.executeSynchronous(afterAttention: afterAttention, gpuBackend: gpuBackend)
    }
}
