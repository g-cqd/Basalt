/// Checked non-negative arithmetic shared by uniform cache shapes and mixed-layer storage plans.
enum CacheSizeArithmetic {
    static func product(_ factors: [Int]) throws(EngineError) -> Int {
        var result = 1
        for factor in factors {
            guard factor >= 0 else { throw EngineError.invalidShape(dimensions: factors) }
            let (next, overflow) = result.multipliedReportingOverflow(by: factor)
            guard !overflow else { throw EngineError.malformedField("key/value cache size overflows Int") }
            result = next
        }
        return result
    }

    static func sum(_ lhs: Int, _ rhs: Int) throws(EngineError) -> Int {
        guard lhs >= 0, rhs >= 0 else { throw EngineError.invalidShape(dimensions: [lhs, rhs]) }
        let (result, overflow) = lhs.addingReportingOverflow(rhs)
        guard !overflow else { throw EngineError.malformedField("key/value cache size overflows Int") }
        return result
    }

    static func requireBudget(_ bytes: Int, limit: Int) throws(EngineError) {
        guard bytes <= limit else {
            throw EngineError.allocationTooLarge(requested: bytes, limit: limit)
        }
    }

    /// Derives from validated primitive dimensions, never from the older unchecked computed products.
    static func recurrentBytes(_ shape: RecurrentStateShape?) throws(EngineError) -> Int {
        guard let shape else { return 0 }
        let geometry = shape.geometry
        let keys = try product([geometry.keyHeadCount, geometry.keyHeadDimension])
        let values = try product([geometry.valueHeadCount, geometry.valueHeadDimension])
        let channels = try sum(product([2, keys]), values)
        let convolution = try product([geometry.convolutionWidth - 1, channels])
        let delta = try product([
            geometry.valueHeadCount, geometry.valueHeadDimension, geometry.keyHeadDimension
        ])
        return try product([sum(convolution, delta), MemoryLayout<Float>.stride, shape.layerCount])
    }
}
