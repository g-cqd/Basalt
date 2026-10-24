extension KeyValueCachePlan {
    /// One requested capacity per trunk block. Planned layers are KV slots in model order, skipping
    /// recurrent blocks; `attentionSlot(ofLayer:)` gives the mapping. This plans, but does not execute,
    /// non-uniform geometry or implement local masks. Complexity: O(layerCount), no tensor allocation.
    public init(
        architecture: ArchitectureMetadata, capacities: [Int],
        storage: QuantisationScheme = .none(.float16), budgetBytes: Int
    ) throws(EngineError) {
        try architecture.validateLayerAttentionCount()
        guard capacities.count == architecture.layerCount else {
            throw EngineError.shapeMismatch(expected: [architecture.layerCount], actual: [capacities.count])
        }
        guard capacities.allSatisfy({ $0 > 0 }) else {
            throw EngineError.invalidShape(dimensions: capacities)
        }
        var layers: [KeyValueLayerShape] = []
        for (layer, capacity) in capacities.enumerated() {
            guard let geometry = try architecture.attentionGeometry(atLayer: layer) else { continue }
            layers.append(try KeyValueLayerShape(geometry: geometry, capacity: capacity))
        }
        let linearCount = architecture.layerCount - layers.count
        let recurrent = architecture.hybrid.map {
            RecurrentStateShape(geometry: $0.linearAttention, layerCount: linearCount)
        }
        try self.init(
            layers: layers, storage: storage,
            recurrentByteCount: CacheSizeArithmetic.recurrentBytes(recurrent), budgetBytes: budgetBytes)
    }
}
