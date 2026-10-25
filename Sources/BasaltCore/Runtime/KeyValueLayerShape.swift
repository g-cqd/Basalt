/// Logical storage needed by one KV-owning layer. Different capacities allow a planner to budget
/// local and global planes separately; this does not implement a sliding attention mask.
public struct KeyValueLayerShape: Sendable, Hashable {
    public let keyValueHeadCount: Int
    public let keyDimension: Int
    public let valueDimension: Int
    public let capacity: Int

    public init(
        keyValueHeadCount: Int, keyDimension: Int, valueDimension: Int, capacity: Int
    ) throws(EngineError) {
        let extents = [keyValueHeadCount, keyDimension, valueDimension, capacity]
        guard extents.allSatisfy({ $0 > 0 }) else {
            throw EngineError.invalidShape(dimensions: extents)
        }
        self.keyValueHeadCount = keyValueHeadCount
        self.keyDimension = keyDimension
        self.valueDimension = valueDimension
        self.capacity = capacity
    }

    /// Copies extents already validated by the immutable uniform shape, without allocating a validation
    /// array on every legacy cache geometry query.
    init(uniform shape: KeyValueCacheShape) {
        self.keyValueHeadCount = shape.keyValueHeadCount
        self.keyDimension = shape.headDimension
        self.valueDimension = shape.headDimension
        self.capacity = shape.capacity
    }

    /// The descriptor already accounts for one key head. Price the remaining keys and all values at
    /// this slot's packing, including quantized block headers, without using a different slot's stride.
    func bytesReadBesideOneKeyPlane(length: Int, storage: QuantisationScheme) throws(EngineError) -> Int {
        guard length >= 0, length <= capacity else {
            throw EngineError.invalidShape(dimensions: [length, capacity])
        }
        let keyRow = try storage.byteCount(forElements: keyDimension)
        let valueRow = try storage.byteCount(forElements: valueDimension)
        let beside = try CacheSizeArithmetic.sum(
            CacheSizeArithmetic.product([keyRow, keyValueHeadCount - 1]),
            CacheSizeArithmetic.product([valueRow, keyValueHeadCount]))
        return try CacheSizeArithmetic.product([beside, length])
    }

    public init(geometry: AttentionLayerGeometry, capacity: Int) throws(EngineError) {
        try self.init(
            keyValueHeadCount: geometry.keyValueHeadCount, keyDimension: geometry.keyDimension,
            valueDimension: geometry.valueDimension, capacity: capacity)
    }
}
