import func Foundation.cosf
import func Foundation.sinf

/// Accumulates the nodes and constants of a decode step, in dependency order, and enforces that a value is defined once — a lowering bug that re-emits a name would silently make one block read another's activations, which `ComputeGraph.validate()` alone can't catch.
struct DecodeGraphBuilder {
    /// Four tables, not two: a grouped-query checkpoint projects queries and keys to different widths; shape convention matches `MILLowering` so one graph means the same thing to both backends.
    struct RotaryTables: Sendable, Hashable {
        let queryCosine: String
        let querySine: String
        let keyCosine: String
        let keySine: String

        static let standard = RotaryTables(
            queryCosine: "rope.cos.query", querySine: "rope.sin.query",
            keyCosine: "rope.cos.key", keySine: "rope.sin.key")

        /// In the order `DecodeGraph` declares them as inputs.
        var all: [String] { [queryCosine, querySine, keyCosine, keySine] }
    }

    let tokenCount: Int

    private(set) var nodes: [GraphNode] = []
    private(set) var constants: [String: TensorView] = [:]
    private var defined: Set<String>

    init(tokenCount: Int, inputs: [String]) {
        self.tokenCount = tokenCount
        self.defined = Set(inputs)
    }

    /// Keyed by the tensor's own name, so a tensor two blocks share (e.g. a tied embedding) is registered and wrapped only once.
    mutating func constant(_ view: TensorView) -> String {
        let name = view.descriptor.name
        constants[name] = view
        defined.insert(name)
        return name
    }

    /// `shape`: extents innermost first (this engine's convention throughout) — e.g. `[width, tokens]` for an activation.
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

extension DecodeGraphBuilder.RotaryTables {
    /// One checkpoint's rotation, the same for its query and key tables; only the head count differs.
    struct Schedule {
        let headDimension: Int
        let pairing: RotaryPairing
        let inverseFrequencies: [Float]
    }

    /// Computed in fp32 with `cosf`/`sinf` — the same expression and precision as `ComputeBackend.rotaryEmbedding`'s reference path, so results are bit-for-bit identical.
    static func fill(
        cosine: inout MutableTensor, sine: inout MutableTensor, positions: [Int], heads: Int,
        schedule: Schedule
    ) {
        let headDimension = schedule.headDimension
        let pairing = schedule.pairing
        let inverseFrequencies = schedule.inverseFrequencies
        let half = headDimension / 2
        cosine.withMutableSpan(of: Float.self) { cosines in
            sine.withMutableSpan(of: Float.self) { sines in
                for (index, position) in positions.enumerated() {
                    for pair in 0 ..< Swift.min(half, inverseFrequencies.count) {
                        let angle = Float(position) * inverseFrequencies[pair]
                        let cosineValue = cosf(angle)
                        let sineValue = sinf(angle)
                        let (first, second) =
                            switch pairing {
                                case .interleaved: (2 * pair, 2 * pair + 1)
                                case .halved: (pair, pair + half)
                            }
                        for head in 0 ..< heads {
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
