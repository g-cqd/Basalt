extension KeyValueCachePlan {
    /// The existing executable cache shape expressed as exact layer spans. Does not allocate tensors.
    init(uniform shape: KeyValueCacheShape) throws(EngineError) {
        let layer = try KeyValueLayerShape(
            keyValueHeadCount: shape.keyValueHeadCount, keyDimension: shape.headDimension,
            valueDimension: shape.headDimension, capacity: shape.capacity)
        let recurrent = try CacheSizeArithmetic.recurrentBytes(shape.recurrent)
        try self.init(
            layers: Array(repeating: layer, count: shape.layerCount), storage: shape.storage,
            recurrentByteCount: recurrent, budgetBytes: CacheSizeArithmetic.sum(shape.byteCount, recurrent))
    }
}
