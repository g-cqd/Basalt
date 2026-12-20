public import BasaltCore
import Foundation
import Metal
import Synchronization

/// Single-command-buffer Metal GPU accelerator for ``DFlash2Model``.
///
/// Pre-wraps every DFlash2 weight tensor (plus shared target `output.weight` and `token_embd.weight`)
/// once at init with zero per-round `MTLBuffer` allocation, runs all layers + dynamic grouped convs +
/// bidirectional Metal FlashAttention + LM head (positions `1 ..< blockSize` only) + GPU Top-K extraction
/// inside ONE Metal command buffer per round, and copies back only `7 × 16 × 8 = 896` bytes for the
/// `< 20 µs` CPU bilinear path selector.
/// SAFETY: all GPU pipelines and weight buffers are immutable after `init`; scratch buffers are used exclusively on one command buffer at a time by the owning serialized session.
public final class MetalDFlash2Accelerator: DFlash2Accelerator, @unchecked Sendable {
    struct WrappedTensor {
        let buffer: any MTLBuffer
        let offset: Int
        let quantisation: QuantisationScheme
        let inner: Int
        let columns: Int
        let backing: TensorView
    }

    struct ScratchState {
        let hiddenA: any MTLBuffer
        let hiddenB: any MTLBuffer
        let normBuf: any MTLBuffer
        let convOutBuf: any MTLBuffer
        let convDynBuf: any MTLBuffer
        let qBuf: any MTLBuffer
        let kBuf: any MTLBuffer
        let vBuf: any MTLBuffer
        let qRotBuf: any MTLBuffer
        let kRotBuf: any MTLBuffer
        let attnBuf: any MTLBuffer
        let gateBuf: any MTLBuffer
        let upBuf: any MTLBuffer
        let actBuf: any MTLBuffer
        let logitsBuf: any MTLBuffer
        let selGateBuf: any MTLBuffer
        let topKIdxBuf: any MTLBuffer
        let topKValBuf: any MTLBuffer
        let qCosBuf: any MTLBuffer
        let qSinBuf: any MTLBuffer
        let kCosBuf: any MTLBuffer
        let kSinBuf: any MTLBuffer
        var injectConcatBuf: any MTLBuffer
        var injectFusedBuf: any MTLBuffer
        var injectKBuf: any MTLBuffer
        var injectVBuf: any MTLBuffer
        var injectKRotBuf: any MTLBuffer
        var injectCosBuf: any MTLBuffer
        var injectSinBuf: any MTLBuffer
        var injectCapacity: Int
    }

    struct WrappedBundle {
        let wrapped: [String: WrappedTensor]
        let f32Const: [String: any MTLBuffer]
        let convBaseBufs: [String: any MTLBuffer]
        let targetOutput: WrappedTensor
        let fcNormValues: [Float]?
    }

    let model: DFlash2Model
    let metal: MetalBackend
    let context: MetalContext
    let wrapped: [String: WrappedTensor]
    let f32Const: [String: any MTLBuffer]
    let convBaseBufs: [String: any MTLBuffer]
    let targetOutput: WrappedTensor
    let fcNormValues: [Float]?

    let convPSO: any MTLComputePipelineState
    let biasPSO: any MTLComputePipelineState
    let postScalePSO: any MTLComputePipelineState
    let topKPSO: any MTLComputePipelineState
    let multiBF16PSO: any MTLComputePipelineState
    let multiF32PSO: any MTLComputePipelineState
    let attnSplitPair: MetalStepEncoding.Pipeline

    let state: Mutex<ScratchState>

    public init(model: DFlash2Model, metal: MetalBackend) throws(EngineError) {
        self.model = model
        self.metal = metal
        self.context = metal.context
        let device = metal.context.device

        let library: any MTLLibrary
        do {
            library = try device.makeDefaultLibrary(bundle: Bundle.module)
        } catch {
            throw EngineError.noBackendAvailable(operation: "MetalDFlash2Accelerator: metallib unavailable: \(error)")
        }
        func makePSO(_ name: String) throws(EngineError) -> any MTLComputePipelineState {
            guard let fn = library.makeFunction(name: name) else {
                throw EngineError.noBackendAvailable(operation: "MetalDFlash2Accelerator: missing kernel \(name)")
            }
            do { return try device.makeComputePipelineState(function: fn) } catch {
                throw EngineError.noBackendAvailable(operation: "MetalDFlash2Accelerator: \(name) PSO failed: \(error)")
            }
        }
        self.convPSO = try makePSO("dflash2_dyn_conv")
        self.biasPSO = try makePSO("dflash2_add_bias")
        self.postScalePSO = try makePSO("dflash2_post_scale")
        self.topKPSO = try makePSO("dflash2_topk_rows")
        self.multiBF16PSO = try makePSO("dflash2_gemv_multi_bf16")
        self.multiF32PSO = try makePSO("dflash2_gemv_multi_f32")

        guard let splitPair = metal.context.flashPipelines.splitPair(headDimension: model.architecture.headDimension)
        else {
            throw EngineError.noBackendAvailable(
                operation: "MetalDFlash2Accelerator: unsupported headDimension \(model.architecture.headDimension)")
        }
        self.attnSplitPair = splitPair

        let bundle = try Self.wrapWeights(model: model, context: metal.context)
        self.wrapped = bundle.wrapped
        self.f32Const = bundle.f32Const
        self.convBaseBufs = bundle.convBaseBufs
        self.targetOutput = bundle.targetOutput
        self.fcNormValues = bundle.fcNormValues
        self.state = Mutex(try Self.allocateScratch(model: model, device: device))
    }

    private static func wrapWeights(model: DFlash2Model, context: MetalContext) throws(EngineError) -> WrappedBundle {
        let device = context.device
        var wrappedMap: [String: WrappedTensor] = [:]
        var f32Map: [String: any MTLBuffer] = [:]
        var convMap: [String: any MTLBuffer] = [:]

        func wrapView(_ name: String, view: TensorView) throws(EngineError) -> WrappedTensor {
            if let existing = wrappedMap[name] { return existing }
            var res: WrappedTensor?
            let ok: Void? = context.withDeviceBuffer(view.bytes) { buf, off in
                res = WrappedTensor(
                    buffer: buf, offset: off, quantisation: view.quantisation,
                    inner: view.shape.dimensions[0],
                    columns: view.shape.dimensions.dropFirst().reduce(1, *),
                    backing: view)
            }
            guard ok != nil, let res else {
                throw EngineError.noBackendAvailable(operation: "MetalDFlash2Accelerator: wrap \(name) failed")
            }
            wrappedMap[name] = res
            return res
        }
        func wrap(_ name: String) throws(EngineError) -> WrappedTensor {
            try wrapView(name, view: try model.weights.view(of: name))
        }
        func uploadF32(_ name: String) throws(EngineError) {
            guard f32Map[name] == nil else { return }
            let vals = try model.weights.view(of: name).materialisedFloat32()
            guard
                let buf = vals.withUnsafeBytes({ raw in
                    unsafe device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)
                })
            else {
                throw EngineError.noBackendAvailable(operation: "MetalDFlash2Accelerator: upload \(name) failed")
            }
            f32Map[name] = buf
        }
        func uploadConv(_ key: String, _ vals: [Float]) throws(EngineError) {
            guard
                let buf = vals.withUnsafeBytes({ raw in
                    unsafe device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)
                })
            else {
                throw EngineError.noBackendAvailable(operation: "MetalDFlash2Accelerator: upload \(key) failed")
            }
            convMap[key] = buf
        }

        _ = try wrap(model.fcName)
        try uploadF32(model.encOutputNormName)
        try uploadF32(model.outputNormName)
        if let tn = model.tokenNormName { try uploadF32(tn) }
        if let sh = model.selectorHiddenName { _ = try wrap(sh) }
        let fcNorm: [Float]? =
            if let fcn = model.fcNormName { try model.weights.view(of: fcn).materialisedFloat32() } else { nil }

        for layer in model.layers {
            try uploadF32(layer.attnNorm)
            try uploadF32(layer.ffnNorm)
            for req in [layer.query, layer.key, layer.output, layer.gate, layer.up, layer.down] { _ = try wrap(req) }
            for opt in [layer.value, layer.attnConvProj, layer.ffnConvProj].compactMap({ $0 }) { _ = try wrap(opt) }
            for opt in [
                layer.queryBias, layer.keyBias, layer.valueBias, layer.outputBias,
                layer.queryNorm, layer.keyNorm, layer.attnPostNorm, layer.ffnPostNorm
            ]
            .compactMap({ $0 }) { try uploadF32(opt) }
            if let b = layer.attnConvBase { try uploadConv("attn.\(layer.index)", b) }
            if let b = layer.ffnConvBase { try uploadConv("ffn.\(layer.index)", b) }
        }
        let head = try wrapView("__lm_head__", view: try model.lmHeadWeightView())
        return WrappedBundle(
            wrapped: wrappedMap, f32Const: f32Map, convBaseBufs: convMap,
            targetOutput: head, fcNormValues: fcNorm)
    }

    private static func allocateScratch(model: DFlash2Model, device: any MTLDevice) throws(EngineError) -> ScratchState
    {
        let arch = model.architecture
        let meta = model.metadata
        let bMax = Swift.max(meta.blockSize, 8)
        let d = arch.embeddingDimension
        let qW = arch.headCount * arch.headDimension
        let kvW = arch.keyValueHeadCount * arch.headDimension
        let ff = arch.feedForwardDimension
        let vocab = model.target.architecture.vocabularySize
        let dynCols =
            meta.convKernelSize > 0 && meta.convGroupSize > 0
            ? (2 * meta.convKernelSize * (d / meta.convGroupSize)) : 16
        let selRank = Swift.max(meta.selectorRank, 16)
        let topK = Swift.max(meta.selectorTopK, 16)
        let injCap = 16
        func alloc(_ count: Int) throws(EngineError) -> any MTLBuffer {
            guard let buf = device.makeBuffer(length: Swift.max(count * 4, 64), options: .storageModeShared) else {
                throw EngineError.noBackendAvailable(operation: "MetalDFlash2Accelerator: scratch alloc failed")
            }
            return buf
        }
        return ScratchState(
            hiddenA: try alloc(d * bMax), hiddenB: try alloc(d * bMax),
            normBuf: try alloc(d * bMax), convOutBuf: try alloc(d * bMax), convDynBuf: try alloc(dynCols * bMax),
            qBuf: try alloc(qW * bMax), kBuf: try alloc(kvW * bMax), vBuf: try alloc(kvW * bMax),
            qRotBuf: try alloc(qW * bMax), kRotBuf: try alloc(kvW * bMax), attnBuf: try alloc(qW * bMax),
            gateBuf: try alloc(ff * bMax), upBuf: try alloc(ff * bMax), actBuf: try alloc(ff * bMax),
            logitsBuf: try alloc(vocab * bMax), selGateBuf: try alloc(selRank * bMax),
            topKIdxBuf: try alloc(topK * bMax), topKValBuf: try alloc(topK * bMax),
            qCosBuf: try alloc(qW * bMax), qSinBuf: try alloc(qW * bMax),
            kCosBuf: try alloc(kvW * bMax), kSinBuf: try alloc(kvW * bMax),
            injectConcatBuf: try alloc(d * meta.targetLayers.count * injCap),
            injectFusedBuf: try alloc(d * injCap), injectKBuf: try alloc(kvW * injCap),
            injectVBuf: try alloc(kvW * injCap), injectKRotBuf: try alloc(kvW * injCap),
            injectCosBuf: try alloc(kvW * injCap), injectSinBuf: try alloc(kvW * injCap),
            injectCapacity: injCap)
    }
}
