/// Tensor-allocation-free footprint/byte-span planning for non-uniform KV layers. Offsets are relative to
/// separate key and value arenas. No buffers, codecs, shared-KV ownership or attention masks are created.
/// Existing host/Metal caches still require uniform geometry until their storage consumers are migrated.
public struct KeyValueCachePlan: Sendable, Hashable {
    public struct Layer: Sendable, Hashable {
        public let shape: KeyValueLayerShape
        public let keyByteOffset: Int
        public let valueByteOffset: Int
        public let keyByteCount: Int
        public let valueByteCount: Int
    }

    public let layers: [Layer]
    public let storage: QuantisationScheme
    public let keyByteCount: Int
    public let valueByteCount: Int
    public let recurrentByteCount: Int
    /// Includes the recurrent reservation, unlike the separate key/value arena byte counts.
    public let byteCount: Int

    /// Plans supported cache packings with checked offsets and an inclusive budget. Empty KV layers
    /// are legal for planning recurrent-only storage. Complexity: O(number of layers), no tensor allocation.
    public init(
        layers: [KeyValueLayerShape], storage: QuantisationScheme = .none(.float16),
        recurrentByteCount: Int = 0, budgetBytes: Int
    ) throws(EngineError) {
        switch storage {
            case .none(.float16), .none(.float32), .q8_0, .kivi4, .kivi2, .tq4, .tq2: break
            default:
                throw EngineError.unsupportedQuantisation("no KV cache codec for \(storage)")
        }
        guard recurrentByteCount >= 0 else {
            throw EngineError.invalidShape(dimensions: [recurrentByteCount])
        }
        var planned: [Layer] = []
        var keyBytes = 0
        var valueBytes = 0
        for layer in layers {
            let keys = try Self.planeBytes(layer, dimension: layer.keyDimension, storage: storage)
            let values = try Self.planeBytes(layer, dimension: layer.valueDimension, storage: storage)
            planned.append(
                Layer(
                    shape: layer, keyByteOffset: keyBytes, valueByteOffset: valueBytes,
                    keyByteCount: keys, valueByteCount: values))
            keyBytes = try CacheSizeArithmetic.sum(keyBytes, keys)
            valueBytes = try CacheSizeArithmetic.sum(valueBytes, values)
        }
        let total = try CacheSizeArithmetic.sum(
            CacheSizeArithmetic.sum(keyBytes, valueBytes), recurrentByteCount)
        try CacheSizeArithmetic.requireBudget(total, limit: budgetBytes)
        self.layers = planned
        self.storage = storage
        self.keyByteCount = keyBytes
        self.valueByteCount = valueBytes
        self.recurrentByteCount = recurrentByteCount
        self.byteCount = total
    }

    private static func planeBytes(
        _ layer: KeyValueLayerShape, dimension: Int, storage: QuantisationScheme
    ) throws(EngineError) -> Int {
        // One position/head must fit complete blocks; do not let a neighbouring head hide a tail.
        let rowBytes = try storage.byteCount(forElements: dimension)
        return try CacheSizeArithmetic.product([rowBytes, layer.keyValueHeadCount, layer.capacity])
    }
}
