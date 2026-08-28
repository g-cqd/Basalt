/// A region of a model, described so a backend that compiles can compile it once and run it per token — deliberately not a compiler IR: no control flow, no dynamic shapes, just a static single-assignment list of named tensor ops.
public struct ComputeGraph: Sendable {
    public let name: String

    public let inputs: [GraphValue]

    public let outputs: [GraphValue]

    /// Compiled *into* the region rather than passed in — resident constants over streamed inputs is what earns the measured 1.9x over the general graph API.
    public let constants: [String: TensorView]

    /// Dependency order: every node's inputs are graph inputs, constants, or an earlier node's output (enforced by `validate()`).
    public let nodes: [GraphNode]

    public init(
        name: String,
        inputs: [GraphValue],
        outputs: [GraphValue],
        constants: [String: TensorView] = [:],
        nodes: [GraphNode]
    ) {
        self.name = name
        self.inputs = inputs
        self.outputs = outputs
        self.constants = constants
        self.nodes = nodes
    }

    public func validate() throws(EngineError) {
        var defined = Set(inputs.map(\.name))
        defined.formUnion(constants.keys)
        for node in nodes {
            for operand in node.inputs where !defined.contains(operand) {
                throw EngineError.malformedField(
                    "graph \(name): node \(node.operation.rawValue) reads undefined \(operand)")
            }
            defined.insert(node.output.name)
        }
        for output in outputs where !defined.contains(output.name) {
            throw EngineError.malformedField("graph \(name): output \(output.name) is never defined")
        }
    }

    public var constantByteCount: Int {
        constants.values.reduce(0) { $0 + $1.descriptor.byteCount }
    }
}

public struct GraphValue: Sendable, Hashable {
    public let name: String
    public let shape: TensorShape

    /// Not decoration: the accelerator's compiler accepts only fp16 at a region's inputs/outputs (rejects fp32/int32/int8/uint8) — interior edges are less restricted.
    public let dataType: TensorDataType

    public init(name: String, shape: TensorShape, dataType: TensorDataType) {
        self.name = name
        self.shape = shape
        self.dataType = dataType
    }
}

public struct GraphNode: Sendable {
    public let operation: GraphOperation
    public let inputs: [String]
    public let output: GraphValue
    public let attributes: GraphAttributes

    public init(
        operation: GraphOperation, inputs: [String], output: GraphValue,
        attributes: GraphAttributes = GraphAttributes()
    ) {
        self.operation = operation
        self.inputs = inputs
        self.output = output
        self.attributes = attributes
    }
}

public enum GraphOperation: String, Sendable, Hashable, Codable, CaseIterable {
    case identity
    case add
    case subtract
    case multiply
    case matmul
    case softmax
    case layerNorm
    case rmsNorm
    case reduceMean
    case exponential
    case absolute
    case relu
    case sigmoid
    case tanh
    case gelu
    case silu
    /// `x·cos + rotate_half(x)·sin`. Takes `cos`/`sin` as operands, not a position list — the same compiled block runs at every position, so positions can't be region attributes.
    case rope

    /// Fused into one node because the cache is state, not a value — an SSA list can only order two nodes through a value passing between them, and splitting append-then-read would leave the ordering unchecked by `validate()`. The cache itself is never an operand; it's passed per-call to `execute`, since one compiled region serves every sequence.
    case attention
}

public struct GraphAttributes: Sendable, Hashable {
    public var epsilon: Float?
    /// Negative counts from the innermost axis.
    public var axis: Int?
    public var scale: Float?
    /// Weights are stored `n` rows of `k`, so a linear projection is `A · Bᵀ` — this is normally true.
    public var transposeRight: Bool?
    /// What the `rope` node's `cos`/`sin` tables were built from — only read by a backend that builds its own tables; ignored when tables arrive as operands.
    public var theta: Float?

    /// Required on a `rope` node — choosing wrong gives fluent text that silently ignores word order, so it's never defaulted.
    public var pairing: RotaryPairing?

    /// Required and not inferable: a `[1, C, 1, S]` activation carries every head on the channel axis, so `C / headDimension` — the per-head rotation count — can't be derived otherwise.
    public var headDimension: Int?

    /// Carried rather than derived: under grouped-query attention, query and key widths differ, so dividing either by `headDimension` can't tell you which count you got.
    public var headCount: Int?

    public var keyValueHeadCount: Int?

    /// A node attribute, not a region property: a whole-model region has one attention node per block, each owning a different cache slice.
    public var layerIndex: Int?

    /// Always set, even at one token where it looks like a no-op — a lowering that inferred broadcast from operand sizes would be silently right at one token and silently wrong at every other width.
    public var rowLength: Int?

    public init(
        epsilon: Float? = nil, axis: Int? = nil, scale: Float? = nil,
        transposeRight: Bool? = nil, theta: Float? = nil, pairing: RotaryPairing? = nil,
        headDimension: Int? = nil, headCount: Int? = nil, keyValueHeadCount: Int? = nil,
        layerIndex: Int? = nil, rowLength: Int? = nil
    ) {
        self.epsilon = epsilon
        self.axis = axis
        self.scale = scale
        self.transposeRight = transposeRight
        self.theta = theta
        self.pairing = pairing
        self.headDimension = headDimension
        self.headCount = headCount
        self.keyValueHeadCount = keyValueHeadCount
        self.layerIndex = layerIndex
        self.rowLength = rowLength
    }
}
