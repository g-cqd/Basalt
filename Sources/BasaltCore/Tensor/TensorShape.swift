/// A tensor's extents, innermost dimension first — matching GGUF's `ne` array and actual memory layout. Safetensors states shapes outermost-first; the MLX loader reverses on the way in so exactly one convention exists past the format boundary.
public struct TensorShape: Sendable, Hashable, Codable {
    public let dimensions: [Int]

    /// Negative extents and `Int` overflow are both reachable from a malformed file, so neither may be a precondition failure.
    public init(_ dimensions: [Int]) throws(EngineError) {
        guard dimensions.allSatisfy({ $0 >= 0 }) else {
            throw EngineError.invalidShape(dimensions: dimensions)
        }
        var product = 1
        for extent in dimensions {
            let (result, overflow) = product.multipliedReportingOverflow(by: extent)
            guard !overflow else { throw EngineError.invalidShape(dimensions: dimensions) }
            product = result
        }
        self.dimensions = dimensions
        self.elementCount = product
    }

    public let elementCount: Int

    public var rank: Int { dimensions.count }

    /// The contiguous extent, i.e. `dimensions[0]` — not "leading" in the row-major-stride sense.
    public var leadingDimension: Int { dimensions.first ?? 1 }

    public var reversed: [Int] { dimensions.reversed() }

    public var isMatrix: Bool { rank == 2 }

    public var isVector: Bool {
        rank == 1 || (rank > 1 && dimensions.dropFirst().allSatisfy { $0 == 1 })
    }
}

extension TensorShape: CustomStringConvertible {
    /// Outermost-first, matching how model cards and error messages elsewhere spell shapes.
    public var description: String {
        "[" + reversed.map(String.init).joined(separator: " x ") + "]"
    }
}
