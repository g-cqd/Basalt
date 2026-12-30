import BasaltAccelerate
import BasaltBackends
import BasaltCore
import BasaltFormats
import BasaltMetal
import Foundation
import Metal

#if AMX
    import BasaltAMX
#endif
#if ANE
    import BasaltANE
#endif
#if canImport(BasaltCoreML)
    import BasaltCoreML
#endif

/// Accelerator mode controlling how prefill & decode execute across Apple Silicon's compute fabrics
/// (Metal GPU, Apple Neural Engine, and CPU AMX).
public enum AcceleratorMode: Sendable, Equatable, CustomStringConvertible {
    /// Default: compiled Metal GPU decode + prefill (plus AMX/Accelerate host floor).
    case metal
    /// Host CPU only (AMX + Accelerate + reference; skips Metal GPU and ANE).
    case cpu
    /// **Public SIP-Safe CoreML ANE Co-Processor**: Metal GPU paired with 100% public Core ML
    /// Apple Neural Engine co-processing (`CoreMLANECoProcessor`), safe under Hardened Runtime,
    /// App Store review, and `Ask` (`traits: []`).
    case coreML
    /// **The Killer Combo**: Full fused multi-layer Apple Neural Engine prefill (`ANEFullTransformer`,
    /// zero per-layer CPU sync, direct unified-memory FP16 KV handoff into `MetalKeyValueCache`)
    /// paired with **Compiled Metal Decode** for generation!
    case aneHybrid(chunkWidth: Int = 256)
    /// **Pure ANE End-to-End**: Full fused multi-layer Apple Neural Engine prefill AND `S = 1` fused
    /// ANE decode (0% GPU utilization, lowest battery/wattage draw).
    case ane(chunkWidth: Int = 256)
    /// Whole-FFN Apple Neural Engine prefill offload (`ANEMultiLayerPrefillOffload` over hardware
    /// `ANESharedEventPair`), auto-chunked at `chunkWidth`.
    case anePrefill(chunkWidth: Int = 64)
    /// Splash-style channel-split GPU + ANE FFN prefill (`ChannelSplitMultiLayerPrefillOffload`
    /// guarded by `ANEWatchdogHandoff`), splitting intermediate channels `F = F_gpu + F_ane`.
    case aneChannelSplit(aneShare: Double = 0.625, chunkWidth: Int = 64)

    public var description: String {
        switch self {
            case .metal: return "metal"
            case .cpu: return "cpu"
            case .coreML: return "coreml"
            case .aneHybrid(let w): return "ane-hybrid(chunk=\(w))"
            case .ane(let w): return "ane(chunk=\(w))"
            case .anePrefill(let w): return "ane-prefill(chunk=\(w))"
            case .aneChannelSplit(let share, let w):
                let scaled = (share * 100).rounded()
                let pct = scaled.isFinite ? Int(Swift.max(0.0, Swift.min(100.0, scaled))) : 0
                return "ane-split(ane=\(pct)%,chunk=\(w))"
        }
    }
}

extension BasaltEngineSession {
    struct DiscoveredBackends {
        let backends: [any ComputeBackend]
        let metal: MetalBackend?
        #if ANE
            let ane: ANEGraphBackend?
        #endif
        #if canImport(BasaltCoreML)
            let coreMLCoProcessor: CoreMLANECoProcessor?
        #endif
        let summary: String
    }

    /// Probes available accelerators (Metal, AMX, Accelerate, public CoreML ANE, private ANE) for `mode`.
    static func discoverBackends(mode: AcceleratorMode) throws -> DiscoveredBackends {
        var backends: [any ComputeBackend] = [ReferenceBackend()]
        var names = ["reference"]
        let skipMetal =
            mode == .cpu
            || {
                if case .ane = mode { return true }
                return false
            }()
        let metal: MetalBackend? =
            skipMetal ? nil : (MetalBackend.probe(calibration: .appleM1).backend as? MetalBackend)
        #if AMX
            let amx = AMXBackend.probe(calibration: .appleM1).backend as? AMXBackend
        #endif
        let acc = AccelerateBackend.probe(calibration: .appleM1).backend
        #if ANE
            let ane: ANEGraphBackend? =
                if mode != .cpu, case .available(let b) = ANEGraphBackend.probe(calibration: .appleM1),
                    let g = b as? ANEGraphBackend
                {
                    g
                } else {
                    nil
                }
        #endif
        #if canImport(BasaltCoreML)
            let coreMLCoProcessor: CoreMLANECoProcessor? =
                mode == .coreML ? (try? CoreMLANECoProcessor.defaultCoProcessor()) : nil
        #endif

        if let metal {
            backends.append(metal)
            names.append("metal(\(metal.identifier.rawValue))")
        }
        #if AMX
            if let amx {
                backends.append(amx)
                names.append("amx")
            }
        #endif
        if let acc {
            backends.append(acc)
            names.append("accelerate")
        }
        #if canImport(BasaltCoreML)
            if coreMLCoProcessor != nil {
                names.append("coreml-ane")
            }
        #endif
        #if ANE
            if ane != nil {
                names.append("ane")
            }
            #if canImport(BasaltCoreML)
                return DiscoveredBackends(
                    backends: backends, metal: metal, ane: ane,
                    coreMLCoProcessor: coreMLCoProcessor,
                    summary: names.joined(separator: ", "))
            #else
                return DiscoveredBackends(
                    backends: backends, metal: metal, ane: ane, summary: names.joined(separator: ", "))
            #endif
        #else
            #if canImport(BasaltCoreML)
                return DiscoveredBackends(
                    backends: backends, metal: metal,
                    coreMLCoProcessor: coreMLCoProcessor,
                    summary: names.joined(separator: ", "))
            #else
                return DiscoveredBackends(
                    backends: backends, metal: metal, summary: names.joined(separator: ", "))
            #endif
        #endif
    }

    #if ANE
        /// Compiles the full fused ANE transformer engine (`--ane-hybrid` or `--ane`), or installs
        /// per-layer ANE FFN prefill offloads (`--ane-prefill` / `--ane-split`).
        static func configureANEAcceleration(
            on model: inout LanguageModel,
            weights: ModelWeights,
            contextCapacity: Int,
            mode: AcceleratorMode,
            ane: ANEGraphBackend?,
            metal: MetalBackend?
        ) async -> (fullANE: ANEFullTransformer?, note: String?) {
            switch mode {
                case .aneHybrid(let chunkWidth):
                    let width = Swift.max(16, chunkWidth)
                    let cap = Swift.min(Swift.max(contextCapacity, width), 2048)
                    do {
                        let engine = try await ANEFullTransformer.compile(
                            weights: weights, prefillChunkWidth: width, pastCapacity: cap,
                            compileDecode: false)
                        return (engine, "ane-hybrid(\(engine.stageCount)stage@\(width)+metal-decode)")
                    } catch {
                        return (nil, "ane-hybrid-fallback(\(error))")
                    }

                case .ane(let chunkWidth):
                    let width = Swift.max(16, chunkWidth)
                    let cap = Swift.min(Swift.max(contextCapacity, width), 2048)
                    do {
                        let engine = try await ANEFullTransformer.compile(
                            weights: weights, prefillChunkWidth: width, pastCapacity: cap,
                            compileDecode: true)
                        let path = engine.usesE5ChainedDecode ? "e5rt-chained" : "staged"
                        return (engine, "ane-full(\(engine.stageCount)stage@\(width),\(path),0%-gpu)")
                    } catch {
                        return (nil, "ane-full-fallback(\(error))")
                    }

                case .anePrefill(let chunkWidth):
                    guard let ane, let dev = MTLCreateSystemDefaultDevice(),
                        weights.architecture.sparsity == nil
                    else { return (nil, nil) }
                    let width = Swift.max(8, chunkWidth)
                    do {
                        model.prefillOffloads[width] = try await ANEMultiLayerPrefillOffload.compile(
                            weights: weights, layerRange: 0 ..< model.layerCount, tokens: width,
                            ane: ane, device: dev)
                        return (nil, "ane-prefill(\(model.layerCount)L@\(width))")
                    } catch {
                        return (nil, "ane-prefill-fallback(\(error))")
                    }

                case .aneChannelSplit(let share, let chunkWidth):
                    guard let ane, let dev = MTLCreateSystemDefaultDevice(),
                        weights.architecture.sparsity == nil
                    else { return (nil, nil) }
                    let width = Swift.max(8, chunkWidth)
                    let gpuPeer: any ComputeBackend = metal ?? ReferenceBackend()
                    do {
                        model.prefillOffloads[width] =
                            try await ChannelSplitMultiLayerPrefillOffload.compile(
                                weights: weights, layerRange: 0 ..< model.layerCount, tokens: width,
                                aneShare: share, ane: ane, gpuBackend: gpuPeer, device: dev)
                        let scaled = (share * 100).rounded()
                        let pct = scaled.isFinite ? Int(Swift.max(0.0, Swift.min(100.0, scaled))) : 0
                        return (
                            nil,
                            "ane-split(\(model.layerCount)L@\(width),ane=\(pct)%)"
                        )
                    } catch {
                        return (nil, "ane-split-fallback(\(error))")
                    }

                case .metal, .cpu, .coreML:
                    return (nil, nil)
            }
        }
    #endif
}

#if ANE
    typealias FullANEHandle = ANEFullTransformer
#else
    typealias FullANEHandle = Never
#endif

extension BasaltEngineSession {
    static func installANE(
        on model: inout LanguageModel,
        weights: ModelWeights,
        contextCapacity: Int,
        mode: AcceleratorMode,
        discovered: DiscoveredBackends
    ) async -> (fullANE: FullANEHandle?, note: String?) {
        if mode == .coreML {
            #if canImport(BasaltCoreML)
                if discovered.coreMLCoProcessor != nil {
                    return (nil, "coreml")
                }
            #endif
            return (nil, "coreml-fallback(unavailable)")
        }
        #if ANE
            return await configureANEAcceleration(
                on: &model, weights: weights, contextCapacity: contextCapacity,
                mode: mode, ane: discovered.ane, metal: discovered.metal)
        #else
            return (nil, nil)
        #endif
    }

    static func resolveEffectiveAccelerator(aneNote: String?, hasMetal: Bool) -> String {
        if let aneNote, !aneNote.contains("fallback") { return aneNote }
        return hasMetal ? "metal" : "cpu"
    }

    /// Zero-cost host diagnostic summary for the public SIP-safe CoreML ANE co-processor mode.
    /// Returns `CoreMLANECoProcessor.hostSummary()` when `mode == .coreML`, and `nil` otherwise.
    public static func coreMLSummary(for mode: AcceleratorMode) -> String? {
        guard mode == .coreML else { return nil }
        #if canImport(BasaltCoreML)
            return CoreMLANECoProcessor.hostSummary()
        #else
            return nil
        #endif
    }
}

extension BasaltEngineSession {
    struct AuxiliaryModels {
        let draftModel: LanguageModel?
        let draftModelName: String?
        let draftCache: (any KeyValueCache)?
        let dflashDrafter: DFlashBlockHeadDrafter?
        let dflash2Model: DFlash2Model?
        let dflash2Cache: (any KeyValueCache)?
        let dflashModelName: String?
        let visionEncoder: VisionEncoder?
        let visionModelName: String?
    }

    struct AuxiliaryLoadContext {
        let loader: ModelLoader
        let targetModel: LanguageModel
        let dispatcher: BackendDispatcher
        let detectedMetal: MetalBackend?
        let contextCapacity: Int
        let cacheBudgetBytes: Int
        let draftModelURL: URL?
        let dflashModelURL: URL?
        let dflashFeatureEncoderFactory: DFlash2Model.FeatureEncoderFactory?
        let mmprojURL: URL?
        let progress: (@Sendable (EngineLoadPhase) -> Void)?
    }

    static func loadAuxiliaryModels(_ ctx: AuxiliaryLoadContext) async throws -> AuxiliaryModels {
        let (loader, targetModel, dispatcher) = (ctx.loader, ctx.targetModel, ctx.dispatcher)
        let (detectedMetal, contextCapacity, cacheBudgetBytes) = (
            ctx.detectedMetal, ctx.contextCapacity, ctx.cacheBudgetBytes
        )
        let (draftModelURL, dflashModelURL, mmprojURL, progress) = (
            ctx.draftModelURL, ctx.dflashModelURL, ctx.mmprojURL, ctx.progress
        )
        let featureEncoderFactory = ctx.dflashFeatureEncoderFactory
        var draftModel: LanguageModel?
        var draftModelName: String?
        var draftCache: (any KeyValueCache)?
        var dflashDrafter: DFlashBlockHeadDrafter?
        var dflash2Model: DFlash2Model?
        var dflash2Cache: (any KeyValueCache)?
        var dflashModelName: String?

        func loadDFlash(at url: URL) throws {
            progress?(.loadingAuxiliary("DFlash drafter"))
            let dflashWeights = try loader.load(at: url)
            if dflashWeights.architecture.dflash != nil {
                var df2 = try DFlash2Model(dflashWeights: dflashWeights, target: targetModel)
                let dShape = try df2.cacheShape(
                    capacity: contextCapacity, storage: .none(.float16),
                    budgetBytes: Swift.max(cacheBudgetBytes / 4, 64 << 20))
                if let detectedMetal {
                    dflash2Cache = try MetalKeyValueCache(shape: dShape, on: detectedMetal)
                    df2.accelerator = try? MetalDFlash2Accelerator(model: df2, metal: detectedMetal)
                } else {
                    dflash2Cache = try InMemoryKeyValueCache(shape: dShape)
                }
                if let featureEncoderFactory {
                    try? df2.attachFeatureEncoder(using: featureEncoderFactory)
                }
                dflash2Model = df2
            } else {
                dflashDrafter = try DFlashBlockHeadDrafter(
                    target: targetModel, dflashWeights: dflashWeights)
            }
            dflashModelName = url.deletingPathExtension().lastPathComponent
        }

        if let draftModelURL {
            progress?(.loadingAuxiliary("draft model"))
            let draftWeights = try loader.load(at: draftModelURL)
            if draftWeights.architecture.dflash != nil {
                try loadDFlash(at: draftModelURL)
            } else {
                var dm = try LanguageModel(
                    weights: draftWeights, dispatcher: dispatcher, allowLayerVariation: true)
                if let detectedMetal {
                    let dShape = try makeShape(
                        architecture: draftWeights.architecture, support: dm.support,
                        capacity: contextCapacity, precision: .float16,
                        budgetBytes: cacheBudgetBytes / 2)
                    let dCache = try MetalKeyValueCache(shape: dShape, on: detectedMetal)
                    let (preparedDraft, _) = await dm.preparingDecode(over: dCache)
                    dm = preparedDraft
                    draftCache = dCache
                }
                draftModel = dm
                draftModelName = draftModelURL.deletingPathExtension().lastPathComponent
            }
        }

        if let dflashModelURL {
            try loadDFlash(at: dflashModelURL)
        }

        var visionEncoder: VisionEncoder?
        var visionModelName: String?
        if let mmprojURL {
            progress?(.loadingAuxiliary("vision projector"))
            let visionWeights = try loader.load(at: mmprojURL)
            visionEncoder = try VisionEncoder(weights: visionWeights, dispatcher: dispatcher)
            visionModelName = mmprojURL.deletingPathExtension().lastPathComponent
        }

        return AuxiliaryModels(
            draftModel: draftModel, draftModelName: draftModelName, draftCache: draftCache,
            dflashDrafter: dflashDrafter, dflash2Model: dflash2Model, dflash2Cache: dflash2Cache,
            dflashModelName: dflashModelName,
            visionEncoder: visionEncoder, visionModelName: visionModelName)
    }
}
