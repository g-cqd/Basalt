/// The geometry of one gated delta-net block, the linear-attention layer Qwen3.5 interleaves with full attention.
///
/// A block like this keeps no keys and values. It keeps two fixed-size tensors per layer, however long the
/// context: the last `convolutionWidth - 1` inputs to a short causal convolution, and a
/// `valueHeadDimension × keyHeadDimension` matrix per value head that is rewritten by every token.
public struct LinearAttentionGeometry: Sendable, Hashable {
    /// Taps of the depthwise causal convolution, the newest input included.
    public let convolutionWidth: Int

    public let keyHeadCount: Int
    public let valueHeadCount: Int
    public let keyHeadDimension: Int
    public let valueHeadDimension: Int

    /// Which key head a value head reads, since there are more value heads than key heads.
    public let valueHeadOrder: ValueHeadOrder

    public init(
        convolutionWidth: Int, keyHeadCount: Int, valueHeadCount: Int, keyHeadDimension: Int,
        valueHeadDimension: Int, valueHeadOrder: ValueHeadOrder
    ) throws(EngineError) {
        let extents = [
            convolutionWidth, keyHeadCount, valueHeadCount, keyHeadDimension, valueHeadDimension
        ]
        guard extents.allSatisfy({ $0 > 0 }), valueHeadCount % keyHeadCount == 0 else {
            throw EngineError.invalidShape(dimensions: extents)
        }
        self.convolutionWidth = convolutionWidth
        self.keyHeadCount = keyHeadCount
        self.valueHeadCount = valueHeadCount
        self.keyHeadDimension = keyHeadDimension
        self.valueHeadDimension = valueHeadDimension
        self.valueHeadOrder = valueHeadOrder
    }

    public var keyWidth: Int { keyHeadCount * keyHeadDimension }
    public var valueWidth: Int { valueHeadCount * valueHeadDimension }

    /// Channels the convolution runs over: queries, keys and values are projected together and convolved
    /// together, in that order.
    public var convolutionChannels: Int { 2 * keyWidth + valueWidth }

    /// Floats of convolution history one layer carries.
    public var convolutionStateCount: Int { (convolutionWidth - 1) * convolutionChannels }

    /// Floats of delta-rule state one layer carries.
    public var deltaStateCount: Int { valueHeadCount * valueHeadDimension * keyHeadDimension }

    public var stateByteCountPerLayer: Int {
        (convolutionStateCount + deltaStateCount) * MemoryLayout<Float>.stride
    }

    public func keyHead(forValueHead valueHead: Int) -> Int {
        let ratio = valueHeadCount / keyHeadCount
        switch valueHeadOrder {
            case .tiled: return valueHead % keyHeadCount
            case .grouped: return valueHead / ratio
        }
    }
}

/// How a checkpoint orders the value heads against the key heads.
///
/// Hugging Face stores them grouped: value heads `0 ..< r` read key head 0, the next `r` read key head 1. The
/// GGUF converter permutes the value-side weights so that a plain tiling (`ggml_repeat`) is right: value head `j`
/// reads key head `j % keyHeadCount`. Reading either file with the other's rule is a model that loads, runs and
/// writes fluent nonsense, so it is a stated property of the file and not a constant.
public enum ValueHeadOrder: String, Sendable, Hashable, Codable {
    case tiled
    case grouped
}

/// Which blocks are linear-attention and what they are made of.
public struct HybridLayout: Sendable, Hashable {
    public let linearAttention: LinearAttentionGeometry

    /// One flag per trunk block; `true` is a linear-attention block, `false` is full attention.
    public let isLinear: [Bool]

    public init(linearAttention: LinearAttentionGeometry, isLinear: [Bool]) {
        self.linearAttention = linearAttention
        self.isLinear = isLinear
    }
}
