import AemiKernels
import Foundation

/// Proposal produced by one parallel pass of ``DFlash2Model/draftBlock``.
public struct DFlash2Proposal: Sendable {
    public let tokens: [Int]
    public let distributions: [[(token: Int, probability: Float)]]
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

/// Native DFlash / DFlash2 block-parallel speculative draft model (`general.architecture == "dflash"`).
public struct DFlash2Model: Sendable {
    struct LayerWeights: Sendable {
        let index: Int
        let attnNorm: String
        let query: String
        let key: String
        let value: String?
        let output: String
        let queryBias: String?
        let keyBias: String?
        let valueBias: String?
        let outputBias: String?
        let queryNorm: String?
        let keyNorm: String?
        let attnPostNorm: String?
        let ffnNorm: String
        let gate: String
        let up: String
        let down: String
        let ffnPostNorm: String?
        let layerOutScale: Float?
        let attnConvBase: [Float]?
        let attnConvProj: String?
        let ffnConvBase: [Float]?
        let ffnConvProj: String?
    }

    public let weights: ModelWeights
    public let architecture: ArchitectureMetadata
    public let metadata: DFlashMetadata
    public let target: LanguageModel
    let dispatcher: BackendDispatcher
    let layers: [LayerWeights]
    let inverseFrequencies: [Float]
    let fcName: String
    let fcNormName: String?
    let encOutputNormName: String
    let outputNormName: String
    let tokenNormName: String?
    let selectorHiddenName: String?
    let selectorPredecessorName: String?
    let selectorSuccessorName: String?
    let maskTokenID: Int
    let attentionScale: Float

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
