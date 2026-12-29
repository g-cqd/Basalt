extension KeyValueCachePlan {
    /// One requested capacity per trunk block. Planned layers are KV slots in model order, skipping
    /// recurrent blocks; `attentionSlot(ofLayer:)` gives the mapping. This plans, but does not execute,
    /// non-uniform geometry or implement local masks. Complexity: O(layerCount), no tensor allocation.
    public init(
        architecture: ArchitectureMetadata, capacities: [Int],
        storage: QuantisationScheme = .none(.float16), budgetBytes: Int,
        support: ArchitectureSupport? = nil
    ) throws(EngineError) {
        try architecture.validateLayerAttentionCount()
        guard capacities.count == architecture.layerCount else {
            throw EngineError.shapeMismatch(expected: [architecture.layerCount], actual: [capacities.count])
        }
        guard capacities.allSatisfy({ $0 > 0 }) else {
            throw EngineError.invalidShape(dimensions: capacities)
        }
        var layers: [KeyValueLayerShape] = []
        var linearCount = 0
        for (layer, capacity) in capacities.enumerated() {
            if architecture.isLinearAttention(layer: layer) {
                linearCount += 1
                continue
            }
            if let support, !support.ownsKV(atLayer: layer) { continue }
            guard let geometry = try architecture.attentionGeometry(atLayer: layer) else { continue }
            let effectiveCapacity: Int
            if let support, let window = support.slidingWindow,
                support.localWindowLayers.indices.contains(layer), support.localWindowLayers[layer]
            {
                effectiveCapacity = Swift.min(capacity, window)
            } else {
                effectiveCapacity = capacity
            }
            layers.append(try KeyValueLayerShape(geometry: geometry, capacity: effectiveCapacity))
        }
        let recurrent =
            linearCount > 0
            ? architecture.hybrid.map {
                RecurrentStateShape(geometry: $0.linearAttention, layerCount: linearCount)
            } : nil
        try self.init(
            layers: layers, storage: storage,
            recurrentByteCount: CacheSizeArithmetic.recurrentBytes(recurrent), budgetBytes: budgetBytes)
    }
}
