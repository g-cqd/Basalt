import BasaltCore
import Metal

#if canImport(MetalPerformanceShaders)
    import MetalPerformanceShaders
#endif

/// Everything one step says to the encoder, resolved as far as a compiled region can resolve it.
/// SAFETY: `MTLBuffer`/`MTLComputePipelineState`/`MPSMatrixMultiplication` references are written once at compilation and read-only afterwards.
struct MetalStepEncoding: @unchecked Sendable {
    #if canImport(MetalPerformanceShaders)
        struct MPSDispatch: @unchecked Sendable {
            let kernel: MPSMatrixMultiplication
            let left: MPSMatrix
            let right: MPSMatrix
            let result: MPSMatrix
        }
    #endif
    /// A buffer binding with its device buffer already found.
    struct Binding {
        /// nil when this binding is one of the cache's two planes — see `plane`.
        let buffer: (any MTLBuffer)?
        let plane: Plane
        let index: Int
        let offset: Int
        let sequenceIndex: Int

        enum Plane { case none, keys, values, convolution, delta, savedConvolution, savedDelta }
    }

    /// What stands at one argument-table index: a buffer or the constant table at an offset, unified because the two evict each other in the same table — modelled apart, a constant could wrongly survive a buffer bound over it.
    enum Occupant: Hashable {
        case source(MetalGraphStep.Source, offset: Int, sequenceIndex: Int)
        case constant(Int)
    }

    /// Pipelines keyed by the bound cache's storage scheme (`f32`, `f16`, `kivi4`, `kivi2`, `tq4`, `tq2`).
    struct Pipeline {
        let float32: any MTLComputePipelineState
        let float16: any MTLComputePipelineState
        let kivi4: (any MTLComputePipelineState)?
        let kivi2: (any MTLComputePipelineState)?
        let tq4: (any MTLComputePipelineState)?
        let tq2: (any MTLComputePipelineState)?

        init(
            float32: any MTLComputePipelineState,
            float16: any MTLComputePipelineState,
            kivi4: (any MTLComputePipelineState)? = nil,
            kivi2: (any MTLComputePipelineState)? = nil,
            tq4: (any MTLComputePipelineState)? = nil,
            tq2: (any MTLComputePipelineState)? = nil
        ) {
            self.float32 = float32
            self.float16 = float16
            self.kivi4 = kivi4
            self.kivi2 = kivi2
            self.tq4 = tq4
            self.tq2 = tq2
        }

        func of(_ storage: QuantisationScheme) -> any MTLComputePipelineState {
            switch storage {
                case .none(.float16): float16
                case .kivi4: kivi4 ?? float32
                case .kivi2: kivi2 ?? float32
                case .tq4: tq4 ?? float32
                case .tq2: tq2 ?? float32
                default: float32
            }
        }

        func of(_ element: TensorDataType) -> any MTLComputePipelineState {
            element == .float32 ? float32 : float16
        }
    }

    let bindings: [Binding]

    /// The pipeline to select, or `nil` when the step before selected the same.
    let pipeline: Pipeline?

    /// Threadgroup memory to set, by cache element type; nil when unchanged from the step before, or when the kernel declares its own and never reads this.
    let scratch: (float32: Int, float16: Int)?

    let constants: [Constant]

    struct Constant {
        let offset: Int
        let index: Int
        /// Whether the table must be (re)bound at `index`, or is already there so only the offset moves.
        let rebind: Bool
    }

    let threadgroups: MTLSize
    let threadsPerThreadgroup: MTLSize
    #if canImport(MetalPerformanceShaders)
        let mpsDispatch: MPSDispatch?
    #endif
}

extension MetalStepEncoding {
    /// A constant is a binding too — `setBytes` occupies the same argument-table index a buffer would, so tracking only buffers here would silently leave a stale buffer's slot uncleared where a constant now sits; `eliding` skips a step's redundant re-binds and is sound only when steps run in true emission order, else it silently binds one kernel's argument at another's leftover slot.
    static func plan(
        _ steps: [MetalGraphStep], context: MetalContext, buffers: [MetalBufferBox],
        constants: [Int], eliding: Bool = true
    ) -> [MetalStepEncoding] {
        var bound: [Int: Occupant] = [:]
        var selected: MetalGraphStep.Kernel?
        var scratch: MetalGraphStep.Scratch = .none
        var planned: [MetalStepEncoding] = []
        planned.reserveCapacity(steps.count)
        for (index, step) in steps.enumerated() {
            #if canImport(MetalPerformanceShaders)
                if case .mpsMatMul(let spec) = step.kernel {
                    bound = [:]
                    selected = nil
                    scratch = .none
                    planned.append(
                        makeMPSEncoding(spec, device: context.device, buffers: buffers))
                    continue
                }
            #endif
            if !eliding {
                bound = [:]
                selected = nil
                scratch = .none
            }
            let changed = diffBindings(of: step, bound: &bound, buffers: buffers)
            let base = index < constants.count ? constants[index] : 0
            let slots = diffConstants(of: step, base: base, bound: &bound)
            let wantsScratch = step.scratch != .none && step.scratch != scratch
            if wantsScratch { scratch = step.scratch }
            let kernels = variants(of: step.kernel)
            let pipeline = selected == step.kernel ? nil : pipelines(of: step.kernel, context: context)
            planned.append(
                makeComputeEncoding(
                    bindings: changed, pipeline: pipeline,
                    scratch: wantsScratch ? lengths(of: step.scratch) : nil,
                    constants: slots, threadgroups: step.threadgroups,
                    threadsPerThreadgroup: MTLSize(
                        width: kernels.float32.threadsPerThreadgroup, height: 1, depth: 1)))
            selected = step.kernel
        }
        return planned
    }

    private static func diffBindings(
        of step: MetalGraphStep, bound: inout [Int: Occupant], buffers: [MetalBufferBox]
    ) -> [Binding] {
        var changed: [Binding] = []
        changed.reserveCapacity(step.bindings.count)
        for binding in step.bindings {
            let seq = binding.source == .buffer(0) ? 0 : step.sequenceIndex
            let seqKey: Int = if case .buffer = binding.source { 0 } else { seq }
            let occupant = Occupant.source(binding.source, offset: binding.offset, sequenceIndex: seqKey)
            guard bound[binding.index] != occupant else { continue }
            bound[binding.index] = occupant
            changed.append(resolve(binding, sequenceIndex: seqKey, buffers: buffers))
        }
        return changed
    }

    private static func diffConstants(
        of step: MetalGraphStep, base: Int, bound: inout [Int: Occupant]
    ) -> [Constant] {
        var slots: [Constant] = []
        for (which, at) in step.constantIndices.enumerated() {
            let offset = base + which * MetalConstantTable.stride
            let standing = bound[at]
            guard standing != .constant(offset) else { continue }
            if case .constant = standing {
                slots.append(Constant(offset: offset, index: at, rebind: false))
            } else {
                slots.append(Constant(offset: offset, index: at, rebind: true))
            }
            bound[at] = .constant(offset)
        }
        return slots
    }

    private static func makeComputeEncoding(
        bindings: [Binding], pipeline: Pipeline?, scratch: (float32: Int, float16: Int)?,
        constants: [Constant], threadgroups: MTLSize, threadsPerThreadgroup: MTLSize
    ) -> MetalStepEncoding {
        #if canImport(MetalPerformanceShaders)
            MetalStepEncoding(
                bindings: bindings, pipeline: pipeline, scratch: scratch, constants: constants,
                threadgroups: threadgroups, threadsPerThreadgroup: threadsPerThreadgroup,
                mpsDispatch: nil)
        #else
            MetalStepEncoding(
                bindings: bindings, pipeline: pipeline, scratch: scratch, constants: constants,
                threadgroups: threadgroups, threadsPerThreadgroup: threadsPerThreadgroup)
        #endif
    }

    #if canImport(MetalPerformanceShaders)
        private static func makeMPSEncoding(
            _ spec: MetalGraphStep.MPSMatMulSpec,
            device: any MTLDevice,
            buffers: [MetalBufferBox]
        ) -> MetalStepEncoding {
            MetalStepEncoding(
                bindings: [], pipeline: nil, scratch: nil, constants: [],
                threadgroups: MTLSize(width: 0, height: 0, depth: 0),
                threadsPerThreadgroup: MTLSize(width: 0, height: 0, depth: 0),
                mpsDispatch: buildMPSDispatch(spec, device: device, buffers: buffers))
        }

        private static func buildMPSDispatch(
            _ spec: MetalGraphStep.MPSMatMulSpec,
            device: any MTLDevice,
            buffers: [MetalBufferBox]
        ) -> MPSDispatch {
            let inType: MPSDataType = spec.inputIsHalf ? .float16 : .float32
            let inElem = spec.inputIsHalf ? 2 : 4
            let outType: MPSDataType = spec.outputIsHalf ? .float16 : .float32
            let outElem = spec.outputIsHalf ? 2 : 4
            let left = MPSMatrix(
                buffer: buffers[spec.inputBuffer].buffer,
                descriptor: MPSMatrixDescriptor(
                    rows: spec.rows, columns: spec.inner, rowBytes: spec.inner * inElem,
                    dataType: inType))
            let right = MPSMatrix(
                buffer: buffers[spec.weightBuffer].buffer,
                descriptor: MPSMatrixDescriptor(
                    rows: spec.columns, columns: spec.inner, rowBytes: spec.inner * 2,
                    dataType: .float16))
            let result = MPSMatrix(
                buffer: buffers[spec.outputBuffer].buffer,
                descriptor: MPSMatrixDescriptor(
                    rows: spec.rows, columns: spec.columns, rowBytes: spec.columns * outElem,
                    dataType: outType))
            let kernel = MPSMatrixMultiplication(
                device: device, transposeLeft: false, transposeRight: true,
                resultRows: spec.rows, resultColumns: spec.columns, interiorColumns: spec.inner,
                alpha: 1.0, beta: 0.0)
            return MPSDispatch(kernel: kernel, left: left, right: right, result: result)
        }
    #endif

    private static func resolve(
        _ binding: MetalGraphStep.Binding, sequenceIndex: Int, buffers: [MetalBufferBox]
    ) -> Binding {
        switch binding.source {
            case .buffer(let index):
                return Binding(
                    buffer: buffers[index].buffer, plane: .none, index: binding.index,
                    offset: binding.offset, sequenceIndex: 0)
            case .cacheKeys:
                return Binding(
                    buffer: nil, plane: .keys, index: binding.index, offset: 0, sequenceIndex: sequenceIndex)
            case .cacheValues:
                return Binding(
                    buffer: nil, plane: .values, index: binding.index, offset: 0, sequenceIndex: sequenceIndex)
            case .recurrentConvolution:
                return Binding(
                    buffer: nil, plane: .convolution, index: binding.index, offset: 0, sequenceIndex: sequenceIndex)
            case .recurrentDelta:
                return Binding(
                    buffer: nil, plane: .delta, index: binding.index, offset: 0, sequenceIndex: sequenceIndex)
            case .checkpointConvolution:
                return Binding(
                    buffer: nil, plane: .savedConvolution, index: binding.index, offset: 0,
                    sequenceIndex: sequenceIndex)
            case .checkpointDelta:
                return Binding(
                    buffer: nil, plane: .savedDelta, index: binding.index, offset: 0, sequenceIndex: sequenceIndex)
        }
    }

    /// The specialised pipeline pair comes from the cache the builder already warmed at emit time; a miss here is a contract violation (one context must both compile and encode), hence the `fatalError` below rather than a fallback.
    private static func pipelines(
        of kernel: MetalGraphStep.Kernel, context: MetalContext
    ) -> Pipeline {
        if case .attentionFlash(let headDimension) = kernel,
            let specialised = context.flashPipelines.pair(headDimension: headDimension)
        {
            return specialised
        }
        if case .attentionFlashTQ(let headDimension) = kernel,
            let specialised = context.flashPipelines.flashTQPair(headDimension: headDimension)
        {
            return specialised
        }
        if case .attentionFlashKIVI(let headDimension) = kernel,
            let specialised = context.flashPipelines.flashKIVIPair(headDimension: headDimension)
        {
            return specialised
        }
        if case .attentionSplit(let headDimension) = kernel {
            guard
                let specialised = context.flashPipelines.splitPair(headDimension: headDimension)
            else {
                fatalError(
                    "attention split pipeline for head \(headDimension) vanished between "
                        + "compile and encode; one context must both build and encode a region")
            }
            return specialised
        }
        if case .attentionFlashDecode(let headDimension) = kernel {
            guard
                let specialised = context.flashPipelines.flashDecodePair(
                    headDimension: headDimension)
            else {
                fatalError(
                    "flash decode pipeline for head \(headDimension) vanished between "
                        + "compile and encode; one context must both build and encode a region")
            }
            return specialised
        }
        if case .attentionFusedDecode(let headDimension) = kernel {
            guard
                let specialised = context.flashPipelines.fusedDecodePair(
                    headDimension: headDimension)
            else {
                fatalError(
                    "fused decode attention pipeline for head \(headDimension) vanished between "
                        + "compile and encode; one context must both build and encode a region")
            }
            return specialised
        }
        if case .attentionFusedDecodeSplit(let headDimension) = kernel {
            guard
                let specialised = context.flashPipelines.fusedDecodeSplitPair(
                    headDimension: headDimension)
            else {
                fatalError(
                    "fused split-K decode attention pipeline for head \(headDimension) vanished "
                        + "between compile and encode; one context must both build and encode a region")
            }
            return specialised
        }
        let kernels = variants(of: kernel)
        if case .cacheAppend = kernel {
            return Pipeline(
                float32: context.pipeline(kernels.float32),
                float16: context.pipeline(kernels.float16),
                kivi4: context.pipeline(.appendCacheKIVI4),
                kivi2: context.pipeline(.appendCacheKIVI2),
                tq4: context.pipeline(.appendCacheTQ4),
                tq2: context.pipeline(.appendCacheTQ2))
        }
        return Pipeline(
            float32: context.pipeline(kernels.float32),
            float16: context.pipeline(kernels.float16))
    }

    static func variants(
        of kernel: MetalGraphStep.Kernel
    ) -> (float32: MetalKernel, float16: MetalKernel) {
        switch kernel {
            case .fixed(let named): (named, named)
            case .cacheAppend: (.appendCacheFloat32, .appendCacheFloat16)
            // Names only, for threadgroup width — the actual pipeline for `.attentionSplit` resolves through the specialised cache above, not this pair.
            case .attentionSplit: (.attentionSplitFloat32, .attentionSplitFloat16)
            case .attentionFlashDecode: (.flashDecodeFloat32, .flashDecodeFloat16)
            case .attentionFusedDecode: (.attentionFusedDecodeFloat32, .attentionFusedDecodeFloat16)
            case .attentionFusedDecodeSplit:
                (.attentionFusedDecodeSplitFloat32, .attentionFusedDecodeSplitFloat16)
            case .attentionFlash: (.attentionFlashFloat32, .attentionFlashFloat16)
            case .attentionFlashTQ: (.attentionFlashTQ4, .attentionFlashTQ4)
            case .attentionFlashKIVI: (.attentionFlashKIVI4, .attentionFlashKIVI4)
            case .mpsMatMul: (.elementwise, .elementwise)
        }
    }

    /// Threadgroup memory by cache element type; only the flash kernel's differs, since its matrix-multiply units require both operands at one type (query and softmax weights use the cache's).
    private static func lengths(
        of scratch: MetalGraphStep.Scratch
    ) -> (float32: Int, float16: Int)? {
        guard scratch != .none else { return nil }
        return (
            scratchLength(of: scratch, elementBytes: TensorDataType.float32.byteWidth),
            scratchLength(of: scratch, elementBytes: TensorDataType.float16.byteWidth)
        )
    }

    static func scratchLength(of scratch: MetalGraphStep.Scratch, elementBytes: Int) -> Int {
        switch scratch {
            case .none: 0
            case .fixed(let bytes): bytes
            case .flash(let headDimension):
                FlashAttentionLayout(headDimension: headDimension, elementBytes: elementBytes)
                    .byteCount
        }
    }
}
