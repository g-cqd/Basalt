import BasaltCore

/// One attention node's shape, read off its attributes and checked once, so the append, the flash reduction and
/// the register reduction all address the cache with the same numbers.
struct MetalAttentionGeometry {
    let heads: Int
    let keyValueHeads: Int
    let headDimension: Int
    let layer: Int
    let scale: Float
    let isBidirectional: Bool
    let slidingWindow: Int
    let readsSharedCache: Bool
    let flashDecodeSplits: Int
    /// Positions this node attends for, derived from the output's width rather than declared.
    let tokens: Int

    var queryWidth: Int { heads * headDimension }
    var keyWidth: Int { keyValueHeads * headDimension }

    /// The reduction's payload. Length, capacity and start are zero here and patched per token from the cache.
    var parameters: AttentionParams {
        AttentionParams(
            headCount: UInt32(heads), keyValueHeadCount: UInt32(keyValueHeads),
            headDimension: UInt32(headDimension), length: 0, tokenCount: UInt32(tokens),
            capacity: 0, start: 0, layer: UInt32(layer), scale: scale,
            bidirectional: isBidirectional ? 1 : 0,
            slidingWindow: UInt32(Swift.max(slidingWindow, 0)))
    }

    /// Refuses a node missing any attribute: none is inferable from a flattened channel axis, and a wrong one
    /// produces fluent output.
    init(of node: GraphNode) throws(EngineError) {
        guard let headDimension = node.attributes.headDimension,
            let heads = node.attributes.headCount,
            let keyValueHeads = node.attributes.keyValueHeadCount,
            let layer = node.attributes.layerIndex,
            let scale = node.attributes.scale
        else {
            throw MetalGraphBuilder.refusal(
                "attention \(node.output.name) needs headDimension, headCount, "
                    + "keyValueHeadCount, layerIndex and scale. None is inferable from a "
                    + "flattened channel axis, and a wrong one produces fluent output")
        }
        guard headDimension > 0, keyValueHeads > 0, heads > 0, layer >= 0,
            heads % keyValueHeads == 0
        else {
            throw MetalGraphBuilder.refusal(
                "attention \(node.output.name): \(heads) query heads do not divide into "
                    + "\(keyValueHeads) key/value heads")
        }
        let queryWidth = heads * headDimension
        guard node.output.shape.elementCount % queryWidth == 0 else {
            throw EngineError.shapeMismatch(
                expected: [queryWidth], actual: [node.output.shape.elementCount])
        }
        self.heads = heads
        self.keyValueHeads = keyValueHeads
        self.headDimension = headDimension
        self.layer = layer
        self.scale = scale
        self.isBidirectional = node.attributes.isBidirectional == true
        self.slidingWindow = node.attributes.slidingWindow ?? 0
        self.readsSharedCache = node.attributes.readsSharedCache == true
        self.flashDecodeSplits = node.attributes.flashDecodeSplits ?? 1
        self.tokens = node.output.shape.elementCount / queryWidth
    }
}
