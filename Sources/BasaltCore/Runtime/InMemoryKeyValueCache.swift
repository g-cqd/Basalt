/// Source-compatible uniform facade over the generalized host cache. The narrow adapter preserves
/// shape, diagnostics and the existing Q8 path without duplicating ring algorithms or using unchecked
/// Sendable inheritance. Existing clients, streaming and compiled providers can keep this specialization.
public final class InMemoryKeyValueCache: KeyValueCache {
    public let shape: KeyValueCacheShape
    private let cache: HostKeyValueCache

    public init(shape: KeyValueCacheShape) throws(EngineError) {
        self.shape = shape
        self.cache = try HostKeyValueCache(uniform: shape)
    }

    public var recurrentState: RecurrentStateStore? { cache.recurrentState }
    public var residentByteCount: Int { cache.residentByteCount }
    public func length(ofLayer layer: Int) -> Int { cache.length(ofLayer: layer) }
    public func evictedCount(ofLayer layer: Int) -> Int { cache.evictedCount(ofLayer: layer) }

    public func append(keys: TensorView, values: TensorView, layer: Int, tokenCount: Int) throws(EngineError) {
        try validate(layer: layer, head: 0)
        try cache.append(keys: keys, values: values, layer: layer, tokenCount: tokenCount)
    }

    public func read(
        _ plane: KeyValuePlane, layer: Int, head: Int, into destination: inout MutableTensor
    ) throws(EngineError) {
        try validate(layer: layer, head: head)
        try cache.read(plane, layer: layer, head: head, into: &destination)
    }

    public func truncate(toLength length: Int, layer: Int) throws(EngineError) {
        try validate(layer: layer, head: 0)
        try cache.truncate(toLength: length, layer: layer)
    }

    public func truncate(toPosition position: Int) throws(EngineError) { try cache.truncate(toPosition: position) }
    public var isIntact: Bool { cache.isIntact }
    public func invalidateAfterFailure() { cache.invalidateAfterFailure() }
    public func reset() { cache.reset() }

    private func validate(layer: Int, head: Int) throws(EngineError) {
        guard layer >= 0, layer < shape.layerCount, head >= 0, head < shape.keyValueHeadCount else {
            throw EngineError.shapeMismatch(
                expected: [shape.layerCount, shape.keyValueHeadCount], actual: [layer, head])
        }
    }
}
