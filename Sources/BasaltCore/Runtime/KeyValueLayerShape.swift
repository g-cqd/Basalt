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

    public init(geometry: AttentionLayerGeometry, capacity: Int) throws(EngineError) {
        try self.init(
            keyValueHeadCount: geometry.keyValueHeadCount, keyDimension: geometry.keyDimension,
            valueDimension: geometry.valueDimension, capacity: capacity)
    }
}
