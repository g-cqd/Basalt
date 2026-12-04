import BasaltAMX
import BasaltANE
import BasaltAccelerate
import BasaltBackends
import BasaltCore
import BasaltMetal
import Foundation
import Metal

/// Accelerator mode controlling how prefill & matrix workloads execute across Apple Silicon's
/// heterogeneous compute fabrics (Metal GPU, Apple Neural Engine, and CPU AMX).
public enum AcceleratorMode: Sendable, Equatable, CustomStringConvertible {
    /// Default: compiled Metal GPU decode + prefill (plus Accelerate/AMX host floor).
    case metal
    /// Whole-FFN Apple Neural Engine prefill offload (`ANEMultiLayerPrefillOffload` over hardware
    /// `ANESharedEventPair` zero-copy `IOSurfaceSharedEvent ↔ MTLSharedEvent`), auto-chunked at
    /// `chunkWidth` (default 64) with Metal handling attention, tail tokens, and decode.
    case anePrefill(chunkWidth: Int = 64)
    /// Splash-style channel-split GPU + ANE FFN prefill (`ChannelSplitMultiLayerPrefillOffload`
    /// guarded by `ANEWatchdogHandoff` fail-open timer), splitting intermediate channels `F = F_gpu + F_ane`
    /// at `aneShare` (default `0.625`) and auto-chunking arbitrary prompts at `chunkWidth`.
    case aneChannelSplit(aneShare: Double = 0.625, chunkWidth: Int = 64)
    /// Multi-accelerator `MultiplexedComputeBackend` partitioning large matrix multiplications
    /// concurrently across **ANE (`ANEMatrixLane`) + Metal GPU + CPU AMX** on unified memory.
    case multiplexed

    public var description: String {
        switch self {
            case .metal: "metal"
            case .anePrefill(let w): "ane-prefill(chunk=\(w))"
            case .aneChannelSplit(let share, let w):
                "ane-split(ane=\(Int((share * 100).rounded()))%,chunk=\(w))"
            case .multiplexed: "multiplexed(ane+metal+amx)"
        }
    }
}

extension BasaltEngineSession {
    struct DiscoveredBackends {
        let backends: [any ComputeBackend]
        let metal: MetalBackend?
        let ane: ANEGraphBackend?
        let summary: String
    }

    /// Probes available accelerators (Metal, AMX, Accelerate, ANE, and optional `MultiplexedComputeBackend`)
    /// for `acceleratorMode`, returning the backend list, detected `MetalBackend`, optional `ANEGraphBackend`,
    /// and human-readable summary string.
    static func discoverBackends(mode: AcceleratorMode) throws -> DiscoveredBackends {
        var backends: [any ComputeBackend] = [ReferenceBackend()]
        var names = ["reference"]
        let metal = MetalBackend.probe(calibration: .appleM1).backend as? MetalBackend
        let amx = AMXBackend.probe(calibration: .appleM1).backend as? AMXBackend
        let acc = AccelerateBackend.probe(calibration: .appleM1).backend
        let ane: ANEGraphBackend? =
            if case .available(let b) = ANEGraphBackend.probe(calibration: .appleM1),
                let g = b as? ANEGraphBackend
            {
                g
            } else {
                nil
            }

        if let metal {
            backends.append(metal)
            names.append("metal(\(metal.identifier.rawValue))")
        }
        if let amx {
            backends.append(amx)
            names.append("amx")
        }
        if let acc {
            backends.append(acc)
            names.append("accelerate")
        }
        if ane != nil {
            names.append("ane")
        }

        if case .multiplexed = mode {
            var lanes: [MultiplexedComputeBackend.Lane] = []
            if let ane {
                lanes.append(.init(backend: ANEMatrixLane(ane: ane), weightShare: 0.60, columnAlignment: 64))
            }
            if let metal {
                lanes.append(.init(backend: metal, weightShare: 0.40, columnAlignment: 64))
            }
            if lanes.count >= 2 {
                let mux = try MultiplexedComputeBackend(lanes: lanes, minimumWorkThreshold: 8 * 512 * 512)
                backends.append(mux)
                names.append("multiplexed(\(lanes.count)-way)")
            }
        }
        return DiscoveredBackends(
            backends: backends, metal: metal, ane: ane, summary: names.joined(separator: ", "))
    }

    /// Compiles and installs `LanguageModel.prefillOffloads[chunkWidth]` when `mode` requests
    /// ANE whole-FFN or Splash-style channel-split prefill. Skips cleanly if ANE/Metal is unavailable
    /// or the model is MoE/non-uniform where FFN tensors don't match dense gated MLP.
    static func installPrefillOffloadsIfNeeded(
        on model: inout LanguageModel,
        weights: ModelWeights,
        mode: AcceleratorMode,
        ane: ANEGraphBackend?,
        metal: MetalBackend?
    ) async -> String? {
        guard let ane, let dev = MTLCreateSystemDefaultDevice(),
            weights.architecture.sparsity == nil
        else { return nil }

        let layers = 0 ..< model.layerCount
        switch mode {
            case .anePrefill(let chunkWidth):
                let width = Swift.max(8, chunkWidth)
                do {
                    let offload = try await ANEMultiLayerPrefillOffload.compile(
                        weights: weights, layerRange: layers, tokens: width,
                        ane: ane, device: dev)
                    model.prefillOffloads[width] = offload
                    return "ane-prefill(\(model.layerCount)L@\(width))"
                } catch {
                    return "ane-prefill-fallback(\(error))"
                }

            case .aneChannelSplit(let share, let chunkWidth):
                let width = Swift.max(8, chunkWidth)
                let gpuPeer: any ComputeBackend = metal ?? ReferenceBackend()
                do {
                    let offload = try await ChannelSplitMultiLayerPrefillOffload.compile(
                        weights: weights, layerRange: layers, tokens: width, aneShare: share,
                        ane: ane, gpuBackend: gpuPeer, device: dev)
                    model.prefillOffloads[width] = offload
                    return "ane-split(\(model.layerCount)L@\(width),ane=\(Int((share * 100).rounded()))%)"
                } catch {
                    return "ane-split-fallback(\(error))"
                }

            case .metal, .multiplexed:
                return nil
        }
    }
}
