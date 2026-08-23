/// A tensor's extents, innermost dimension first.
///
/// Innermost-first matches GGUF's `ne` array and is the order the memory is
/// actually laid out in, so `dimensions[0]` is always the contiguous axis and
/// the stride arithmetic reads the same way it runs. Safetensors states shapes
/// outermost-first; the MLX loader reverses on the way in so that exactly one
/// convention exists past the format boundary.
public struct TensorShape: Sendable, Hashable, Codable {
    /// Extents, innermost (contiguous) first.
    public let dimensions: [Int]

    /// - Throws: ``EngineError/invalidShape(dimensions:)`` for a negative
    ///   extent or a product that overflows `Int`. Both are reachable from a
    ///   malformed file, so neither may be a precondition failure: a bad
    ///   download must be an error the caller can report, not a crash.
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

    /// The product of every extent. Precomputed because the dispatcher's cost
    /// model asks for it once per operation and the loader asks once per
    /// tensor.
    public let elementCount: Int

    /// Number of axes.
    public var rank: Int { dimensions.count }

    /// The contiguous extent — the row length for a row-major matrix.
    public var leadingDimension: Int { dimensions.first ?? 1 }

    /// Extents outermost-first, the order safetensors and NumPy print.
    public var reversed: [Int] { dimensions.reversed() }

    /// A shape is a matrix when it has exactly two axes.
    public var isMatrix: Bool { rank == 2 }

    /// A shape is a vector when it has one axis, or when every axis but the
    /// contiguous one is 1 — the shape a decode activation arrives in.
    public var isVector: Bool {
        rank == 1 || (rank > 1 && dimensions.dropFirst().allSatisfy { $0 == 1 })
    }
}

extension TensorShape: CustomStringConvertible {
    /// Printed outermost-first, because that is how model cards and error
    /// messages elsewhere in the ecosystem spell shapes.
    public var description: String {
        "[" + reversed.map(String.init).joined(separator: " x ") + "]"
    }
}
