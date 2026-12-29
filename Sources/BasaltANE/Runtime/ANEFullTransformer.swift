import AemiKernel
public import BasaltCore
import Foundation

/// **Full Fused ANE Transformer Engine** — compiles an entire multi-layer LLM (all attention +
/// RoPE + multi-head GQA causal attention + FFN + final norm) into 1–3 fused Apple Neural Engine
/// programs with **ZERO per-layer CPU round-trips**!
///
/// Drives two first-class Apple Silicon modes:
/// 1. **The Killer Combo (`prefillNormalisedLastState`)**: runs full prompt prefill fused on Apple
///    Neural Engine, directly scatters FP16 K/V into `MetalKeyValueCache` (`ChannelMajorFP16KeyValueSink`),
///    and hands off seamlessly to **Compiled Metal Decode**.
/// 2. **Pure ANE End-to-End (`decodeNormalisedState`)**: compiles `S = 1` fused ANE decode stages
///    executing 100% of transformer compute on ANE with **0% GPU utilization** and minimum power draw.
public final class ANEFullTransformer: Sendable {
    /// Minimum decode sequence width padded on ANE to avoid fatal IOKit `0xe00002c2`
    /// (`ANE_ProgramSendRequest`) on M5 / macOS 27 when decoding with `S = 1` or `S = 2`.
    public static let minimumDecodeSequenceWidth = 4

    /// Pads any requested decode sequence width to at least `4` (and a multiple of `4`),
    /// preventing M5 / macOS 27 `0xe00002c2` crashes while keeping valid token extraction exact.
    public static func paddedDecodeSequenceWidth(_ sequenceLength: Int) -> Int {
        let floored = Swift.max(minimumDecodeSequenceWidth, sequenceLength)
        return (floored + 3) & ~3
    }

    public let architecture: ArchitectureMetadata
    public let stageCount: Int
    public let prefillChunkWidth: Int
    public let pastCapacity: Int

    let weights: ModelWeights
    let support: ArchitectureSupport
    let embeddingName: String
    let outputHeadName: String
    let inverseFrequencies: [Float]
    let prefillStages: [CompiledStage]
    let decodeStages: [CompiledStage]?
    let e5DecodePipeline: ANEE5ChainedPipeline?
    let kvState: Lock<ANEKVState>

    /// `true` when Pure-ANE decode runs on an Espresso `e5rt` chained execution stream with
    /// ping-pong hidden buffers and resident `state<>` KV buffers (one host submission per token).
    public var usesE5ChainedDecode: Bool { e5DecodePipeline != nil }

    struct CompiledStage: Sendable {
        let layerRange: Range<Int>
        let graph: ANECompiledGraph
        let sequenceLength: Int
        let pastCapacity: Int
    }

    struct ANEKVState: Sendable {
        var kPlanes: [[Float16]]
        var vPlanes: [[Float16]]
        var length: Int = 0
    }

    private init(
        weights: ModelWeights,
        support: ArchitectureSupport,
        embeddingName: String,
        outputHeadName: String,
        inverseFrequencies: [Float],
        prefillChunkWidth: Int,
        pastCapacity: Int,
        prefillStages: [CompiledStage],
        decodeStages: [CompiledStage]?,
        e5DecodePipeline: ANEE5ChainedPipeline?
    ) {
        self.weights = weights
        self.architecture = weights.architecture
        self.support = support
        self.embeddingName = embeddingName
        self.outputHeadName = outputHeadName
        self.inverseFrequencies = inverseFrequencies
        self.prefillChunkWidth = prefillChunkWidth
        self.pastCapacity = pastCapacity
        self.prefillStages = prefillStages
        self.decodeStages = decodeStages
        self.e5DecodePipeline = e5DecodePipeline
        self.stageCount = prefillStages.count

        let kvDim = weights.architecture.keyValueHeadCount * weights.architecture.headDimension
        let emptyPlane = [Float16](repeating: 0, count: kvDim * Swift.max(1, pastCapacity))
        self.kvState = Lock(
            ANEKVState(
                kPlanes: Array(repeating: emptyPlane, count: weights.architecture.layerCount),
                vPlanes: Array(repeating: emptyPlane, count: weights.architecture.layerCount)))
    }

    public static func compile(
        weights: ModelWeights,
        prefillChunkWidth: Int = 256,
        pastCapacity: Int = 1024,
        compileDecode: Bool = false,
        useE5ChainedDecode: Bool = true
    ) async throws(EngineError) -> ANEFullTransformer {
        guard case .available = ANERuntime.availability else {
            throw EngineError.unsupportedOperation(
                backend: "ane.full", operation: ANERuntime.availability.reason ?? "ANE unavailable")
        }
        let arch = weights.architecture
        guard arch.hybrid == nil, arch.sparsity == nil, arch.layerAttention == nil else {
            throw EngineError.unsupportedArchitecture(
                feature: "full ANE transformer",
                detail: "ANEFullTransformer supports dense uniform transformers (Llama/Qwen2/Qwen3/SmolLM2)")
        }
        let support = try ArchitectureSupport(of: weights)
        let embName =
            weights.contains("token_embd.weight") ? "token_embd.weight" : "model.embed_tokens.weight"
        let headName: String =
            if weights.contains("output.weight") {
                "output.weight"
            } else if weights.contains("lm_head.weight") {
                "lm_head.weight"
            } else {
                embName
            }
        let ranges = Self.partitionLayers(weights: weights)
        let prefillStages = try await compileStageRanges(
            weights: weights, support: support, ranges: ranges,
            sequenceLength: prefillChunkWidth, pastCapacity: pastCapacity)
        let decodePast = Swift.max(pastCapacity, prefillChunkWidth)
        var e5Decode: ANEE5ChainedPipeline?
        if compileDecode, useE5ChainedDecode, ANEE5ChainedPipeline.isAvailable {
            e5Decode = try? await compileE5ChainedDecode(
                weights: weights, support: support, ranges: ranges, pastCapacity: decodePast)
        }
        let decodeStages: [CompiledStage]? =
            if compileDecode, e5Decode == nil {
                try await compileStageRanges(
                    weights: weights, support: support, ranges: ranges,
                    sequenceLength: Self.minimumDecodeSequenceWidth, pastCapacity: decodePast)
            } else {
                nil
            }
        return ANEFullTransformer(
            weights: weights, support: support, embeddingName: embName, outputHeadName: headName,
            inverseFrequencies: support.rotary.table(ofLayer: 0),
            prefillChunkWidth: prefillChunkWidth, pastCapacity: pastCapacity,
            prefillStages: prefillStages, decodeStages: decodeStages, e5DecodePipeline: e5Decode)
    }

    public func reset() {
        kvState.withLock { state in
            state.length = 0
            for l in state.kPlanes.indices {
                state.kPlanes[l] = [Float16](repeating: 0, count: state.kPlanes[l].count)
                state.vPlanes[l] = [Float16](repeating: 0, count: state.vPlanes[l].count)
            }
        }
        try? e5DecodePipeline?.zeroStates()
    }

    /// Executes full fused ANE prefill over `tokens` (arbitrary length, auto-chunked in blocks of
    /// `prefillChunkWidth`), populates `externalCache` (`MetalKeyValueCache`), and returns `[D, 1]` FP32.
    public func prefillNormalisedLastState(
        tokens: [Int],
        into externalCache: (any KeyValueCache)? = nil
    ) throws(EngineError) -> MutableTensor {
        guard !tokens.isEmpty else {
            throw EngineError.shapeMismatch(expected: [1], actual: [0])
        }
        if pastCapacity > 0, tokens.count > pastCapacity {
            throw EngineError.cacheCapacityExceeded(requested: tokens.count, capacity: pastCapacity)
        }
        reset()
        externalCache?.reset()

        let dim = architecture.embeddingDimension
        let chunkS = prefillChunkWidth
        var lastHidden = [Float](repeating: 0, count: dim)
        var offset = 0
        while offset < tokens.count {
            let validCount = Swift.min(chunkS, tokens.count - offset)
            let outFP16 = try runStages(
                stages: prefillStages,
                tokens: Array(tokens[offset ..< (offset + validCount)]),
                startPosition: offset,
                validCount: validCount,
                mirrorTo: externalCache)
            if offset + validCount == tokens.count {
                let col = validCount - 1
                for c in 0 ..< dim { lastHidden[c] = Float(outFP16[c * chunkS + col]) }
            }
            offset += validCount
        }
        if let e5DecodePipeline {
            try syncPrefilledKVToE5States(e5DecodePipeline)
        }
        return try RHTStateCodec.makeFloatTensor(lastHidden, shape: [dim, 1])
    }

    /// Executes a single fused ANE decode step (`S = 1`) for `token` at `position` (0% GPU usage).
    public func decodeNormalisedState(
        token: Int,
        position: Int
    ) throws(EngineError) -> MutableTensor {
        guard position < pastCapacity else {
            throw EngineError.cacheCapacityExceeded(requested: position + 1, capacity: pastCapacity)
        }
        let dim = architecture.embeddingDimension
        if let e5DecodePipeline {
            let outFP16 = try runE5ChainedDecode(
                pipeline: e5DecodePipeline, token: token, position: position)
            return try RHTStateCodec.makeFloatTensor(
                (0 ..< dim).map { Float(outFP16[$0]) }, shape: [dim, 1])
        }
        guard let decodeStages else {
            throw EngineError.unsupportedOperation(
                backend: "ane.full", operation: "decodeNormalisedState requires compileDecode: true")
        }
        let decodeS = decodeStages[0].sequenceLength
        let outFP16 = try runStages(
            stages: decodeStages, tokens: [token], startPosition: position, validCount: 1,
            mirrorTo: nil)
        return try RHTStateCodec.makeFloatTensor(
            (0 ..< dim).map { Float(outFP16[$0 * decodeS]) }, shape: [dim, 1])
    }

    /// Projects a normalised hidden state `[D, 1]` through the LM head via `dispatcher`.
    public func projectLogits(
        normalisedState: MutableTensor,
        dispatcher: BackendDispatcher
    ) throws(EngineError) -> [Float] {
        let headW = try weights.view(of: outputHeadName)
        let req = try MatrixMultiplyRequest(
            input: try normalisedState.view(named: "ane_final"), weights: headW)
        let backend = try dispatcher.backend(for: req.descriptor)
        var out = MutableTensor(dataType: .float32, shape: req.outputShape)
        try backend.matrixMultiply(req, into: &out)
        return try out.toFloat32Array()
    }
}

// MARK: - Stage Compilation & Execution

extension ANEFullTransformer {
    private struct StageRunContext {
        let qCos: Data
        let qSin: Data
        let kCos: Data
        let kSin: Data
        let maskBytes: Data
        let startPosition: Int
        let validCount: Int
    }

    private static func partitionLayers(weights: ModelWeights) -> [Range<Int>] {
        let arch = weights.architecture
        let d = arch.embeddingDimension
        let qDim = arch.headCount * arch.headDimension
        let kvDim = arch.keyValueHeadCount * arch.headDimension
        let paramsPerLayer = d * (qDim + 2 * kvDim + qDim) + 3 * d * arch.feedForwardDimension
        let gateQuant = try? weights.view(of: "blk.0.ffn_gate.weight").quantisation
        let bytesPerLayer: Int
        if gateQuant == .none(.float16) {
            bytesPerLayer = Swift.max(1, paramsPerLayer * 2)
        } else if let q = gateQuant,
            ANEFullTransformerProgram.Builder.isNativeInt4Quantisation(q)
        {
            bytesPerLayer = Swift.max(1, (paramsPerLayer + 1) / 2)
        } else {
            bytesPerLayer = Swift.max(1, paramsPerLayer)
        }
        let layersPerStage = Swift.max(1, Swift.min(arch.layerCount, (176 << 20) / bytesPerLayer))
        var ranges: [Range<Int>] = []
        var start = 0
        while start < arch.layerCount {
            let end = Swift.min(start + layersPerStage, arch.layerCount)
            ranges.append(start ..< end)
            start = end
        }
        return ranges
    }

    private static func compileStageRanges(
        weights: ModelWeights,
        support: ArchitectureSupport,
        ranges: [Range<Int>],
        sequenceLength: Int,
        pastCapacity: Int
    ) async throws(EngineError) -> [CompiledStage] {
        var stages: [CompiledStage] = []
        stages.reserveCapacity(ranges.count)
        for (i, range) in ranges.enumerated() {
            let spec = ANEFullTransformerProgram.StageSpec(
                layerRange: range, sequenceLength: sequenceLength,
                pastCapacity: pastCapacity, includeFinalNorm: i == ranges.count - 1)
            let program = try ANEFullTransformerProgram.build(
                weights: weights, support: support, spec: spec)
            let compiled = try await compileMILOnThread(program: program)
            stages.append(
                CompiledStage(
                    layerRange: range, graph: compiled,
                    sequenceLength: sequenceLength, pastCapacity: pastCapacity))
        }
        return stages
    }

    private static func compileMILOnThread(program: MILProgram) async throws(EngineError) -> ANECompiledGraph {
        let outcome: Result<ANECompiledGraph, EngineError> = await withCheckedContinuation { cont in
            let thread = Thread {
                do throws(EngineError) {
                    let g = try ANECompiledGraph(
                        program: program, backend: ANEGraphBackend.backendIdentifier,
                        coveredNodes: 0 ..< 1,
                        dispatchOverheadSeconds: ANEGraphConstraints.dispatchOverheadSeconds)
                    cont.resume(returning: .success(g))
                } catch {
                    cont.resume(returning: .failure(error))
                }
            }
            thread.name = "basalt.ane.full.compile"
            thread.qualityOfService = .userInitiated
            thread.start()
        }
        return try outcome.get()
    }

    private func runStages(
        stages: [CompiledStage],
        tokens: [Int],
        startPosition: Int,
        validCount: Int,
        mirrorTo externalCache: (any KeyValueCache)?
    ) throws(EngineError) -> [Float16] {
        let nH = architecture.headCount
        let nKV = architecture.keyValueHeadCount
        let hd = architecture.headDimension
        let s = stages[0].sequenceLength
        let pastC = stages[0].pastCapacity

        var curHidden = try gatherEmbeddingsChannelMajorFP16(tokens: tokens, paddedS: s)
        let (qCos, qSin) = buildRoPETables(
            startPos: startPosition, validCount: validCount, paddedS: s, heads: nH, headDim: hd)
        let (kCos, kSin) =
            (nKV == nH)
            ? (qCos, qSin)
            : buildRoPETables(
                startPos: startPosition, validCount: validCount, paddedS: s, heads: nKV, headDim: hd)
        let runCtx = StageRunContext(
            qCos: qCos, qSin: qSin, kCos: kCos, kSin: kSin,
            maskBytes: buildAdditiveMask(
                startPos: startPosition, validCount: validCount, paddedS: s, pastC: pastC),
            startPosition: startPosition, validCount: validCount)

        for stage in stages {
            curHidden = try executeStage(
                stage: stage, inputHidden: curHidden, context: runCtx, mirrorTo: externalCache)
        }
        if pastC > 0 {
            kvState.withLock { $0.length = Swift.max($0.length, startPosition + validCount) }
        }
        return curHidden
    }

    private func executeStage(
        stage: CompiledStage,
        inputHidden: [Float16],
        context: StageRunContext,
        mirrorTo externalCache: (any KeyValueCache)?
    ) throws(EngineError) -> [Float16] {
        let dim = architecture.embeddingDimension
        let kvDim = architecture.keyValueHeadCount * architecture.headDimension
        let s = stage.sequenceLength
        var outHidden = [Float16](repeating: 0, count: dim * s)
        var exportedKV: [(layer: Int, k: [Float16], v: [Float16])] = []
        exportedKV.reserveCapacity(stage.layerRange.count)

        let xData = Self.fp16Data(inputHidden)
        var hScratch = MutableTensor(dataType: .float16, shape: try TensorShape([dim * s]))
        var kScratch = MutableTensor(dataType: .float16, shape: try TensorShape([kvDim * s]))
        var vScratch = MutableTensor(dataType: .float16, shape: try TensorShape([kvDim * s]))
        let uploadPast = stage.pastCapacity > 0 && context.startPosition > 0

        let evalError: EngineError? = stage.graph.state.withLock { st in
            do throws(EngineError) {
                try writeStageInputs(
                    model: &st.model, xData: xData, context: context, uploadPast: uploadPast)
                try st.model.evaluate()
                let read = try readStageOutputs(
                    model: st.model, layerRange: stage.layerRange,
                    hScratch: &hScratch, kScratch: &kScratch, vScratch: &vScratch)
                outHidden = read.hidden
                exportedKV = read.kv
                return nil
            } catch {
                return error
            }
        }
        if let evalError { throw evalError }

        commitInternalKV(
            exportedKV, pastCapacity: stage.pastCapacity, stride: s,
            startPosition: context.startPosition, validCount: context.validCount)
        if let externalCache {
            try mirrorKVToExternalCache(
                exportedKV, cache: externalCache, stride: s, validCount: context.validCount)
        }
        return outHidden
    }

    private func writeStageInputs(
        model: inout ANEModel, xData: Data, context: StageRunContext, uploadPast: Bool
    ) throws(EngineError) {
        for (i, binding) in model.inputs.enumerated() {
            switch binding.name {
                case "x": try model.write(xData, toInput: i)
                case "qcos": try model.write(context.qCos, toInput: i)
                case "qsin": try model.write(context.qSin, toInput: i)
                case "kcos": try model.write(context.kCos, toInput: i)
                case "ksin": try model.write(context.kSin, toInput: i)
                case "mask": try model.write(context.maskBytes, toInput: i)
                default:
                    guard uploadPast else { continue }
                    try writePastKVInput(binding.name, index: i, model: &model)
            }
        }
    }

    private func writePastKVInput(
        _ name: String, index: Int, model: inout ANEModel
    ) throws(EngineError) {
        let isK = name.hasPrefix("kc_")
        guard isK || name.hasPrefix("vc_"), let layer = Int(name.dropFirst(3)) else { return }
        let data = kvState.withLock { st in
            Self.fp16Data(isK ? st.kPlanes[layer] : st.vPlanes[layer])
        }
        try model.write(data, toInput: index)
    }

    private func readStageOutputs(
        model: borrowing ANEModel,
        layerRange: Range<Int>,
        hScratch: inout MutableTensor,
        kScratch: inout MutableTensor,
        vScratch: inout MutableTensor
    ) throws(EngineError) -> (hidden: [Float16], kv: [(layer: Int, k: [Float16], v: [Float16])]) {
        var hidden: [Float16] = []
        var kMap: [Int: [Float16]] = [:]
        var vMap: [Int: [Float16]] = [:]
        for (i, binding) in model.outputs.enumerated() {
            if binding.name == "out" {
                try model.read(output: i, into: &hScratch)
                hidden = Self.extractFloat16Array(hScratch)
            } else if binding.name.hasPrefix("k_"), let layer = Int(binding.name.dropFirst(2)) {
                try model.read(output: i, into: &kScratch)
                kMap[layer] = Self.extractFloat16Array(kScratch)
            } else if binding.name.hasPrefix("v_"), let layer = Int(binding.name.dropFirst(2)) {
                try model.read(output: i, into: &vScratch)
                vMap[layer] = Self.extractFloat16Array(vScratch)
            }
        }
        let kv = layerRange.compactMap { layer -> (layer: Int, k: [Float16], v: [Float16])? in
            guard let k = kMap[layer], let v = vMap[layer] else { return nil }
            return (layer, k, v)
        }
        return (hidden, kv)
    }

    private func commitInternalKV(
        _ exportedKV: [(layer: Int, k: [Float16], v: [Float16])],
        pastCapacity pastC: Int, stride s: Int, startPosition: Int, validCount: Int
    ) {
        guard pastC > 0 else { return }
        let kvDim = architecture.keyValueHeadCount * architecture.headDimension
        kvState.withLock { state in
            for item in exportedKV {
                for c in 0 ..< kvDim {
                    let dst = c * pastC + startPosition
                    let src = c * s
                    for t in 0 ..< validCount {
                        state.kPlanes[item.layer][dst + t] = item.k[src + t]
                        state.vPlanes[item.layer][dst + t] = item.v[src + t]
                    }
                }
            }
        }
    }

    private func mirrorKVToExternalCache(
        _ exportedKV: [(layer: Int, k: [Float16], v: [Float16])],
        cache: any KeyValueCache, stride s: Int, validCount: Int
    ) throws(EngineError) {
        if let fastSink = cache as? any ChannelMajorFP16KeyValueSink {
            for item in exportedKV {
                try fastSink.appendFromChannelMajorFP16(
                    keys: item.k, values: item.v, layer: item.layer,
                    tokenCount: validCount, channelStride: s)
            }
            return
        }
        let kvDim = architecture.keyValueHeadCount * architecture.headDimension
        var kTok = MutableTensor(dataType: .float16, shape: try TensorShape([kvDim, validCount]))
        var vTok = MutableTensor(dataType: .float16, shape: try TensorShape([kvDim, validCount]))
        for item in exportedKV {
            Self.transposeChannelMajorToTokenMajor(item.k, kvDim: kvDim, stride: s, count: validCount, into: &kTok)
            Self.transposeChannelMajorToTokenMajor(item.v, kvDim: kvDim, stride: s, count: validCount, into: &vTok)
            try cache.append(
                keys: try kTok.view(named: "ane_k_\(item.layer)"),
                values: try vTok.view(named: "ane_v_\(item.layer)"),
                layer: item.layer, tokenCount: validCount)
        }
    }

    private static func transposeChannelMajorToTokenMajor(
        _ src: [Float16], kvDim: Int, stride s: Int, count: Int, into dstTensor: inout MutableTensor
    ) {
        dstTensor.withMutableSpan(of: Float16.self) { dst in
            for t in 0 ..< count {
                let rowOff = t * kvDim
                for c in 0 ..< kvDim { dst[rowOff + c] = src[c * s + t] }
            }
        }
    }
}
