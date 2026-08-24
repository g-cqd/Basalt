import func Foundation.cosf
import func Foundation.sinf

/// Accumulates the nodes and constants of a decode step, in dependency order.
///
/// A builder rather than an array literal because the graph is assembled by
/// thirty copies of ``TransformerBlockLowering`` that each need to name a value
/// the previous one produced, and because every weight tensor a block reads has
/// to land in one `constants` dictionary whatever which block reached for it.
///
/// It enforces one thing and refuses to guess about anything else: **a value is
/// defined once**. Re-emitting a name is a lowering bug — two blocks writing
/// `attn_norm` would silently make block 3 read block 2's normalisation — and it
/// is caught here rather than by ``ComputeGraph/validate()``, which can only see
/// that a name was defined and not that it was defined twice.
struct DecodeGraphBuilder {
    /// The four rotation tables every block shares.
    ///
    /// Shared because a rotation depends on the position and the frequency
    /// series and on nothing about the block, so thirty blocks read the same
    /// four values. Four rather than two because a grouped-query checkpoint
    /// projects queries and keys to different widths, and
    /// ``GraphOperation/rope`` takes tables at its activation's own shape — the
    /// convention `MILLowering` already enforces, kept here so one graph can
    /// mean the same thing to two backends.
    struct RotaryTables: Sendable, Hashable {
        let queryCosine: String
        let querySine: String
        let keyCosine: String
        let keySine: String

        static let standard = RotaryTables(
            queryCosine: "rope.cos.query", querySine: "rope.sin.query",
            keyCosine: "rope.cos.key", keySine: "rope.sin.key")

        /// Every table, in the order ``DecodeGraph`` declares them as inputs.
        var all: [String] { [queryCosine, querySine, keyCosine, keySine] }
    }

    /// Positions in one step. One, for the reasons on ``TransformerBlockLowering``.
    let tokenCount: Int

    private(set) var nodes: [GraphNode] = []
    private(set) var constants: [String: TensorView] = [:]
    private var defined: Set<String>

    /// - Parameter inputs: names supplied at execution time, which are defined
    ///   before any node runs.
    init(tokenCount: Int, inputs: [String]) {
        self.tokenCount = tokenCount
        self.defined = Set(inputs)
    }

    /// Registers a weight tensor as a compiled-in constant.
    ///
    /// Keyed by the tensor's own name, so a tensor two blocks share — a tied
    /// embedding read as both the table and the head — is registered once and
    /// wrapped once.
    ///
    /// - Returns: the name the graph refers to it by.
    /// - Complexity: O(1).
    mutating func constant(_ view: TensorView) -> String {
        let name = view.descriptor.name
        constants[name] = view
        defined.insert(name)
        return name
    }

    /// Appends one node.
    ///
    /// - Parameter shape: extents innermost first, the engine's convention
    ///   throughout — `[width, tokens]` for an activation.
    /// - Returns: `name`, so a caller can thread values through in one
    ///   expression.
    /// - Throws: ``EngineError/malformedField(_:)`` when `name` is already
    ///   defined, or ``EngineError/invalidShape(dimensions:)`` for a shape that
    ///   cannot be indexed.
    /// - Complexity: O(*operands*).
    @discardableResult
    mutating func emit(
        _ operation: GraphOperation, _ inputs: [String], named name: String, shape: [Int],
        attributes: GraphAttributes = GraphAttributes()
    ) throws(EngineError) -> String {
        guard !defined.contains(name) else {
            throw EngineError.malformedField(
                "decode graph: \(name) is defined twice; a lowering that reuses a value name "
                    + "makes one block read another's activations")
        }
        nodes.append(
            GraphNode(
                operation: operation, inputs: inputs,
                output: GraphValue(
                    name: name, shape: try TensorShape(shape), dataType: .float32),
                attributes: attributes))
        defined.insert(name)
        return name
    }
}

// MARK: - Rotation tables

extension DecodeGraphBuilder.RotaryTables {
    /// Fills one table pair with the rotation for `positions`.
    ///
    /// **The tables carry the activation's own shape**, so every head of every
    /// token holds the same `headDimension` values and both elements of a
    /// rotated pair hold the *same* angle's cosine. That redundancy is the
    /// point: it lets a kernel apply the rotation with two multiplies and an add
    /// per element and no knowledge of the pairing, and it is what
    /// ``GraphOperation/rope`` already documents its operands to be.
    ///
    /// The angle is `position · inverseFrequency[pair]` evaluated in fp32 with
    /// `cosf` and `sinf` — the same expression, in the same precision, that
    /// ``ComputeBackend/rotaryEmbedding(_:into:)``'s reference implementation
    /// uses. A rotation computed here is therefore bit-for-bit the rotation the
    /// per-operation path computes, which is one fewer thing for a token-identity
    /// gate to have to absorb.
    ///
    /// - Parameters:
    ///   - cosine: `heads · headDimension · positions.count` fp32 elements.
    ///   - sine: the same.
    ///   - inverseFrequencies: one per rotated pair, from
    ///     ``ArchitectureSupport/inverseFrequencies``.
    /// - Complexity: O(*positions* · *heads* · *headDimension*).
    static func fill(
        cosine: inout MutableTensor, sine: inout MutableTensor, positions: [Int], heads: Int,
        headDimension: Int, pairing: RotaryPairing, inverseFrequencies: [Float]
    ) {
        let half = headDimension / 2
        cosine.withMutableSpan(of: Float.self) { cosines in
            sine.withMutableSpan(of: Float.self) { sines in
                for (index, position) in positions.enumerated() {
                    for pair in 0..<Swift.min(half, inverseFrequencies.count) {
                        let angle = Float(position) * inverseFrequencies[pair]
                        let cosineValue = cosf(angle)
                        let sineValue = sinf(angle)
                        let (first, second) =
                            switch pairing {
                            case .interleaved: (2 * pair, 2 * pair + 1)
                            case .halved: (pair, pair + half)
                            }
                        for head in 0..<heads {
                            let base = (index * heads + head) * headDimension
                            cosines[base + first] = cosineValue
                            cosines[base + second] = cosineValue
                            sines[base + first] = sineValue
                            sines[base + second] = sineValue
                        }
                    }
                }
            }
        }
    }
}
