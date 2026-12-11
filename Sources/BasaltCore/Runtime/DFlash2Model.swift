import AemiKernels
import Foundation

/// Proposal produced by one parallel pass of ``DFlash2Model/draftBlock``.
public struct DFlash2Proposal: Sendable {
    public let tokens: [Int]
    public let distributions: [[(token: Int, probability: Float)]]

    public init(tokens: [Int], distributions: [[(token: Int, probability: Float)]]) {
        self.tokens = tokens
        self.distributions = distributions
    }
}

/// Sampling configuration passed into ``DFlash2Model/draftBlock``.
public struct DFlash2DraftSampling: Sendable {
    public let temperature: Float
    public let pMin: Float
    public let probabilistic: Bool

    public init(temperature: Float = 0, pMin: Float = 0, probabilistic: Bool = false) {
        self.temperature = temperature
        self.pMin = pMin
        self.probabilistic = probabilistic
    }
}

/// Optional hardware-accelerated execution backend for ``DFlash2Model`` (e.g., single-command-buffer
/// Metal GPU execution in `BasaltMetal`).
public protocol DFlash2Accelerator: Sendable {
    func inject(
        layerInputs: [Int: MutableTensor],
        positions: [Int],
        into draftCache: any KeyValueCache
    ) throws(EngineError)

    func draftBlock(
        anchorToken: Int,
        startPosition: Int,
        maximumDraft: Int,
        cache draftCache: any KeyValueCache,
        sampling: DFlash2DraftSampling,
        generator: inout SeededGenerator
    ) throws(EngineError) -> DFlash2Proposal

    /// Optional GPU-fused target LM-head projection + greedy per-row `argmax` (returns `rows` token IDs
    /// directly without copying `[vocab, rows]` FP32 logits back to host memory). Return `nil` to fall back.
    func greedyTargetArgmax(normalised: MutableTensor, rows: Int) throws(EngineError) -> [Int]?
}

extension DFlash2Accelerator {
    public func greedyTargetArgmax(normalised: MutableTensor, rows: Int) throws(EngineError) -> [Int]? { nil }
}

/// Native DFlash / DFlash2 block-parallel speculative draft model (`general.architecture == "dflash"`).
public struct DFlash2Model: Sendable {
    public struct LayerWeights: Sendable {
        public let index: Int
        public let attnNorm: String
        public let query: String
        public let key: String
        public let value: String?
        public let output: String
        public let queryBias: String?
        public let keyBias: String?
        public let valueBias: String?
        public let outputBias: String?
        public let queryNorm: String?
        public let keyNorm: String?
        public let attnPostNorm: String?
        public let ffnNorm: String
        public let gate: String
        public let up: String
        public let down: String
        public let ffnPostNorm: String?
        public let layerOutScale: Float?
        public let attnConvBase: [Float]?
        public let attnConvProj: String?
        public let ffnConvBase: [Float]?
        public let ffnConvProj: String?
    }

    public let weights: ModelWeights
    public let architecture: ArchitectureMetadata
    public let metadata: DFlashMetadata
    public let target: LanguageModel
    public let layers: [LayerWeights]
    public let inverseFrequencies: [Float]
    public let fcName: String
    public let fcNormName: String?
    public let encOutputNormName: String
    public let outputNormName: String
    public let tokenNormName: String?
    public let selectorHiddenName: String?
    public let selectorPredecessorName: String?
    public let selectorSuccessorName: String?
    public let maskTokenID: Int
    public let attentionScale: Float
    public typealias FeatureEncoderHook = @Sendable ([[Float]], Int) throws(EngineError) -> [Float]
    public typealias FeatureEncoderFactory =
        @Sendable (
            _ tapCount: Int, _ dim: Int, _ fcRowMajor: [Float], _ normGain: [Float], _ epsilon: Float
        ) throws -> FeatureEncoderHook

    public var accelerator: (any DFlash2Accelerator)?
    /// Optional external feature fusion encoder (e.g. `BasaltSilicon.ANEDFlash2FeatureEncoder`) used for
    /// multi-token target feature fusion (`fc` + `enc.output_norm`) when `tokenCount >= 8`.
    public var featureEncoderHook: FeatureEncoderHook?
    let dispatcher: BackendDispatcher

    /// Materialises `fc.weight` and `enc.output_norm.weight` in FP32 and attaches a custom feature encoder
    /// (such as Apple Neural Engine HWX offload via `ANEDFlash2FeatureEncoder`).
    public mutating func attachFeatureEncoder(using factory: FeatureEncoderFactory) throws(EngineError) {
        let fcVals = try weights.view(of: fcName).materialisedFloat32()
        let normVals = try weights.view(of: encOutputNormName).materialisedFloat32()
        do {
            self.featureEncoderHook = try factory(
                metadata.targetLayers.count, architecture.embeddingDimension,
                fcVals, normVals, architecture.normEpsilon)
        } catch let error as EngineError {
            throw error
        } catch {
            throw EngineError.unsupportedArchitecture(
                feature: "dflash2-feature-encoder", detail: String(describing: error))
        }
    }

    /// Initializes a DFlash / DFlash2 drafter paired with `target`.
    public init(dflashWeights: ModelWeights, target: LanguageModel) throws(EngineError) {
        guard let meta = dflashWeights.architecture.dflash else {
            throw EngineError.unsupportedArchitecture(
                feature: "DFlash draft model",
                detail: "expected general.architecture == 'dflash', got '\(dflashWeights.architecture.architecture)'")
        }
        let arch = dflashWeights.architecture
        guard arch.embeddingDimension == target.architecture.embeddingDimension else {
            throw EngineError.shapeMismatch(
                expected: [target.architecture.embeddingDimension], actual: [arch.embeddingDimension])
        }
        for req in ["fc.weight", "enc.output_norm.weight", "output_norm.weight"] where !dflashWeights.contains(req) {
            throw EngineError.missingTensor(name: req)
        }
        var resolvedLayers: [LayerWeights] = []
        resolvedLayers.reserveCapacity(arch.layerCount)
        for i in 0 ..< arch.layerCount {
            resolvedLayers.append(try Self.resolveLayer(i, in: dflashWeights))
        }

        self.maskTokenID = meta.maskTokenID ?? (target.architecture.vocabularySize - 1)
        self.weights = dflashWeights
        self.architecture = arch
        self.metadata = meta
        self.target = target
        self.dispatcher = target.dispatcher
        self.layers = resolvedLayers
        self.inverseFrequencies = RotaryScaling.none.inverseFrequencies(
            headDimension: arch.ropeDimension, theta: arch.ropeTheta)
        self.fcName = "fc.weight"
        self.fcNormName = dflashWeights.contains("fc_norm.weight") ? "fc_norm.weight" : nil
        self.encOutputNormName = "enc.output_norm.weight"
        self.outputNormName = "output_norm.weight"
        self.tokenNormName = dflashWeights.contains("token_embd_norm.weight") ? "token_embd_norm.weight" : nil
        self.selectorHiddenName =
            dflashWeights.contains("selector_hidden.weight") ? "selector_hidden.weight" : nil
        self.selectorPredecessorName =
            dflashWeights.contains("selector_predecessor.weight") ? "selector_predecessor.weight" : nil
        self.selectorSuccessorName =
            dflashWeights.contains("selector_successor.weight") ? "selector_successor.weight" : nil
        let explicitScale = dflashWeights.metadata.float(["dflash.attention.scale"], default: 0)
        self.attentionScale =
            explicitScale != 0 ? explicitScale : (1.0 / Float(arch.headDimension).squareRoot())
    }

    /// Creates a matching draft KV cache geometry for `capacity` positions.
    public func cacheShape(
        capacity: Int, storage: QuantisationScheme = .none(.float16), budgetBytes: Int = 1 << 30
    ) throws(EngineError) -> KeyValueCacheShape {
        try KeyValueCacheShape(
            layerCount: architecture.layerCount,
            keyValueHeadCount: architecture.keyValueHeadCount,
            headDimension: architecture.headDimension,
            capacity: capacity,
            storage: storage,
            eviction: .slidingWindow,
            budgetBytes: budgetBytes)
    }

    /// Returns the LM-head weight view (own `output.weight` or shared target head) for hardware backends.
    public func lmHeadWeightView() throws(EngineError) -> TensorView {
        if weights.contains("output.weight") { return try weights.view(of: "output.weight") }
        return try target.weights.view(of: target.outputName)
    }

    /// Embeds `[anchorToken, mask, ..., mask]` (`blockLen` rows of `embeddingDimension` floats).
    public func embedBlockFloats(anchorToken: Int, blockLen: Int) throws(EngineError) -> [Float] {
        var tokens = [Int](repeating: maskTokenID, count: blockLen)
        tokens[0] = anchorToken
        let hasOwn = weights.contains("token_embd.weight")
        let table = try (hasOwn ? weights.view(of: "token_embd.weight") : target.weights.view(of: target.embeddingName))
        let d = architecture.embeddingDimension
        let scaleRaw = weights.metadata.float(["dflash.embedding_scale"], default: 0)
        let scale: Float = scaleRaw == 0 ? 1.0 : scaleRaw
        var tmp = MutableTensor(dataType: .float32, shape: try TensorShape([d, blockLen]))
        var row = MutableTensor(dataType: .float32, shape: try TensorShape([d]))
        try LanguageModel.gather(token: anchorToken, from: table, scale: scale, index: 0, into: &tmp, row: &row)
        if blockLen > 1 {
            try LanguageModel.gather(token: maskTokenID, from: table, scale: scale, index: 1, into: &tmp, row: &row)
            tmp.withMutableSpan(of: Float.self) { dst in
                for pos in 2 ..< blockLen {
                    for c in 0 ..< d { dst[pos * d + c] = dst[d + c] }
                }
            }
        }
        return try tmp.toFloat32Array()
    }

    private static func resolveLayer(_ i: Int, in w: ModelWeights) throws(EngineError) -> LayerWeights {
        func opt(_ name: String) -> String? { w.contains(name) ? name : nil }
        let outScale: Float? =
            if let name = opt("blk.\(i).layer_output_scale.weight") {
                try w.view(of: name).materialisedFloat32().first
            } else { nil }
        let attnBase: [Float]? =
            if let name = opt("blk.\(i).attn_conv_base") {
                try w.view(of: name).materialisedFloat32()
            } else { nil }
        let ffnBase: [Float]? =
            if let name = opt("blk.\(i).ffn_conv_base") {
                try w.view(of: name).materialisedFloat32()
            } else { nil }
        return LayerWeights(
            index: i,
            attnNorm: "blk.\(i).attn_norm.weight",
            query: "blk.\(i).attn_q.weight",
            key: "blk.\(i).attn_k.weight",
            value: opt("blk.\(i).attn_v.weight"),
            output: "blk.\(i).attn_output.weight",
            queryBias: opt("blk.\(i).attn_q.bias"),
            keyBias: opt("blk.\(i).attn_k.bias"),
            valueBias: opt("blk.\(i).attn_v.bias"),
            outputBias: opt("blk.\(i).attn_output.bias"),
            queryNorm: opt("blk.\(i).attn_q_norm.weight"),
            keyNorm: opt("blk.\(i).attn_k_norm.weight"),
            attnPostNorm: opt("blk.\(i).post_attention_norm.weight"),
            ffnNorm: "blk.\(i).ffn_norm.weight",
            gate: "blk.\(i).ffn_gate.weight",
            up: "blk.\(i).ffn_up.weight",
            down: "blk.\(i).ffn_down.weight",
            ffnPostNorm: opt("blk.\(i).post_ffw_norm.weight") ?? opt("blk.\(i).ffn_post_norm.weight"),
            layerOutScale: outScale,
            attnConvBase: attnBase,
            attnConvProj: opt("blk.\(i).attn_conv_proj.weight"),
            ffnConvBase: ffnBase,
            ffnConvProj: opt("blk.\(i).ffn_conv_proj.weight"))
    }
}
