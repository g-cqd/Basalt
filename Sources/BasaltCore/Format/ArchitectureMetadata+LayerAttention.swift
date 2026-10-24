extension ArchitectureMetadata {
    /// Geometry for a trunk layer, or nil for a recurrent block. The global fields remain the
    /// default for older callers. An override must contain exactly one entry per trunk block.
    public func attentionGeometry(atLayer layer: Int) throws(EngineError) -> AttentionLayerGeometry? {
        try validateLayerAttentionCount()
        guard layer >= 0, layer < layerCount else {
            throw EngineError.invalidShape(dimensions: [layer, layerCount])
        }
        guard !isLinearAttention(layer: layer) else { return nil }
        if let layerAttention { return layerAttention[layer] }
        return try AttentionLayerGeometry(
            headCount: headCount, keyValueHeadCount: keyValueHeadCount, keyDimension: headDimension,
            ropeDimension: ropeDimension)
    }

    /// Representation is not execution: old uniform consumers must not ignore a declared override.
    func requireUniformAttentionGeometry() throws(EngineError) {
        try validateLayerAttentionCount()
        guard let layerAttention else { return }
        for (layer, geometry) in layerAttention.enumerated() where !isLinearAttention(layer: layer) {
            guard geometry.headCount == headCount, geometry.keyValueHeadCount == keyValueHeadCount,
                geometry.keyDimension == headDimension, geometry.valueDimension == headDimension,
                geometry.ropeDimension == ropeDimension
            else {
                throw EngineError.unsupportedArchitecture(
                    feature: "per-layer attention geometry",
                    detail: "layer \(layer) declares geometry the uniform runtime cannot execute; "
                        + "planning its storage does not implement its attention")
            }
        }
    }

    func validateLayerAttentionCount() throws(EngineError) {
        if let layerAttention, layerAttention.count != layerCount {
            throw EngineError.shapeMismatch(expected: [layerCount], actual: [layerAttention.count])
        }
    }
}
