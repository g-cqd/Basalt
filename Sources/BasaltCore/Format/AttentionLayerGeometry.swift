/// Projection and rotary widths of one attention layer. This describes geometry, not support for
/// local masks, cross-layer sharing or an execution backend. Keys and values need not have equal widths.
public struct AttentionLayerGeometry: Sendable, Hashable {
    public let headCount: Int
    public let keyValueHeadCount: Int
    public let keyDimension: Int
    public let valueDimension: Int
    public let ropeDimension: Int

    /// Rejects non-positive extents and a rotary slice that is odd or exceeds the key width.
    public init(
        headCount: Int, keyValueHeadCount: Int, keyDimension: Int,
        valueDimension: Int? = nil, ropeDimension: Int? = nil
    ) throws(EngineError) {
        let valueDimension = valueDimension ?? keyDimension
        let ropeDimension = ropeDimension ?? keyDimension
        let extents = [headCount, keyValueHeadCount, keyDimension, valueDimension, ropeDimension]
        guard extents.allSatisfy({ $0 > 0 }), ropeDimension <= keyDimension,
            ropeDimension % 2 == 0
        else { throw EngineError.invalidShape(dimensions: extents) }
        self.headCount = headCount
        self.keyValueHeadCount = keyValueHeadCount
        self.keyDimension = keyDimension
        self.valueDimension = valueDimension
        self.ropeDimension = ropeDimension
    }
}
