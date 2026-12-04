/// Immutable model-side requirements, resolved once rather than rebuilding geometry on every token.
/// Support still refuses nonuniform model attention. This validates a generalized cache, not new math.
struct DecoderCacheRequirements: Sendable {
    let attention: [AttentionLayerGeometry]
    let recurrent: RecurrentStateShape?

    init(architecture: ArchitectureMetadata, depth: Int, support: ArchitectureSupport? = nil) throws(EngineError) {
        var attention: [AttentionLayerGeometry] = []
        var linearCount = 0
        for layer in 0 ..< depth {
            if architecture.isLinearAttention(layer: layer) {
                linearCount += 1
                continue
            }
            if let support, !support.ownsKV(atLayer: layer) { continue }
            if let geometry = try architecture.attentionGeometry(atLayer: layer) {
                attention.append(geometry)
            }
        }
        self.attention = attention
        if linearCount > 0, let hybrid = architecture.hybrid {
            self.recurrent = RecurrentStateShape(geometry: hybrid.linearAttention, layerCount: linearCount)
        } else {
            self.recurrent = nil
        }
    }

    /// Metadata/capacity checks do not hand out mutable recurrent state, so compiled cache checkpoints
    /// remain untouched. A host forward separately validates the actual store before its first mutation.
    func validate(_ cache: any DecoderCache, tokenCount: Int) throws(EngineError) {
        try cache.requireIntact()
        guard cache.layerCount >= attention.count else {
            throw EngineError.shapeMismatch(expected: [attention.count], actual: [cache.layerCount])
        }
        try cache.requireCapacity(for: tokenCount, layerCount: attention.count)
        var first: (capacity: Int, policy: KeyValueCacheEviction)?
        var sameRetention = true
        var rolls = false
        for (slot, geometry) in attention.enumerated() {
            let shape = try Self.validateLayer(
                cache, slot: slot, slots: attention.count,
                expected: (geometry.keyValueHeadCount, geometry.keyDimension, geometry.valueDimension))
            let policy = try cache.eviction(ofLayer: slot)
            if let first {
                sameRetention = sameRetention && first.capacity == shape.capacity && first.policy == policy
            } else {
                first = (shape.capacity, policy)
            }
            rolls = rolls || policy == .slidingWindow
        }
        guard !rolls || sameRetention else {
            throw EngineError.unsupportedArchitecture(
                feature: "per-layer attention retention",
                detail:
                    "different rolling capacities or policies are refused until per-layer attention retention is implemented"
            )
        }
        if let recurrent { try Self.validateRecurrence(cache.recurrentShape, required: recurrent) }
    }

    func hostRecurrentState(in cache: any DecoderCache) throws(EngineError) -> RecurrentStateStore? {
        let store = cache.recurrentState
        guard store?.isIntact != false else { throw EngineError.cacheStateInvalid }
        if let recurrent { try Self.validateRecurrence(store?.shape, required: recurrent) }
        return store
    }

    @discardableResult
    static func validateLayer(
        _ cache: any DecoderCache, slot: Int, slots: Int,
        expected: (heads: Int, key: Int, value: Int)
    ) throws(EngineError) -> KeyValueLayerShape {
        let shape = try cache.layerShape(at: slot)
        let dimsOk: Bool
        if cache is any KeyValueCache {
            // A uniform device cache may pad narrower layers (e.g. Gemma 4 256-dim local alongside 512-dim global).
            dimsOk =
                shape.keyValueHeadCount == expected.heads
                && shape.keyDimension >= expected.key
                && shape.valueDimension >= expected.value
        } else {
            dimsOk =
                shape.keyValueHeadCount == expected.heads
                && shape.keyDimension == expected.key
                && shape.valueDimension == expected.value
        }
        guard dimsOk else {
            var wanted = [slots, expected.heads, expected.key]
            var actual = [cache.layerCount, shape.keyValueHeadCount, shape.keyDimension]
            if shape.valueDimension != expected.value {
                wanted.append(expected.value)
                actual.append(shape.valueDimension)
            }
            throw EngineError.shapeMismatch(expected: wanted, actual: actual)
        }
        return shape
    }

    private static func validateRecurrence(
        _ actual: RecurrentStateShape?, required: RecurrentStateShape
    ) throws(EngineError) {
        guard let actual, actual.geometry == required.geometry, actual.layerCount >= required.layerCount else {
            throw EngineError.unsupportedArchitecture(
                feature: "a cache without recurrent state",
                detail:
                    "the decoder needs \(required.layerCount) recurrent slots with its declared geometry before any block runs"
            )
        }
    }
}
