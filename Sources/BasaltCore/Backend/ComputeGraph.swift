/// A region of a model, described so that a backend which compiles can compile
/// it once and run it per token.
///
/// **Why this exists at all.** The fastest unit on this machine measured 9534
/// GFLOP/s in fp16 when the whole computation was handed to it as one compiled
/// procedure with its weights resident, against 5115 through a general graph
/// API and 2287 on the GPU. But it also has a **dispatch floor of 89-116 µs
/// that does not depend on shape** — 0.112 ms at C=1024 and 0.116 ms at C=4096
/// — so a single-token decode is purely latency-bound. Dispatching once per
/// layer costs 32 × 0.115 ms ≈ 3.7 ms per token and caps the machine at about
/// 270 tokens per second *however fast the arithmetic is*.
///
/// A protocol that only offered per-operation primitives could therefore never
/// use that unit well. This is the second level of participation: a backend is
/// handed a region — ideally the whole model, at minimum a transformer block —
/// compiles it once, and pays the floor once per token instead of once per
/// operation.
///
/// **Deliberately not a compiler IR.** No control flow, no dynamic shapes, no
/// subgraphs. It is a static single-assignment list of tensor operations with
/// named values, which is the least that can express a transformer block and
/// the most that every target can lower without a pass manager. A backend
/// lowers it to whatever it speaks; nothing in this file knows what that is.
public struct ComputeGraph: Sendable {
    /// A name for the region, used in diagnostics and as a compilation cache
    /// key.
    public let name: String

    /// Values supplied at execution time — activations, positions, the KV
    /// cache.
    public let inputs: [GraphValue]

    /// Values read back after execution.
    public let outputs: [GraphValue]

    /// Weights, to be compiled *into* the region rather than passed in.
    ///
    /// This is the field that earns the 1.9x. The hand-built path beat the
    /// general graph API because its weights were resident constants rather
    /// than streamed inputs; a backend that treats these as inputs gets the
    /// lower number.
    public let constants: [String: TensorView]

    /// Operations in dependency order. Every node's inputs are either graph
    /// inputs, constants, or the output of an earlier node.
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

    /// Checks that every value a node reads is defined before it.
    ///
    /// - Throws: ``EngineError/malformedField(_:)`` naming the first
    ///   undefined value. Cheap, and it turns a class of lowering bug into a
    ///   message instead of a compile failure inside a backend's toolchain,
    ///   where the diagnostics are someone else's.
    /// - Complexity: O(*nodes* · *operands*).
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

    /// Bytes of weight this region would compile in.
    ///
    /// - Complexity: O(*constants*).
    public var constantByteCount: Int {
        constants.values.reduce(0) { $0 + $1.descriptor.byteCount }
    }
}

/// A named tensor flowing through a graph.
public struct GraphValue: Sendable, Hashable {
    public let name: String
    public let shape: TensorShape

    /// Element type at this edge.
    ///
    /// Not decoration. On build 26A5388g the accelerator's compiler **rejects
    /// fp32, int32, int8 and uint8 on a region's inputs and outputs** — only
    /// fp16 is accepted — so a graph whose boundary types are wrong fails at
    /// compile rather than at run, and the type has to be visible here for a
    /// backend to reject it early. Interior edges are less restricted.
    public let dataType: TensorDataType

    public init(name: String, shape: TensorShape, dataType: TensorDataType) {
        self.name = name
        self.shape = shape
        self.dataType = dataType
    }
}

/// One operation in a graph.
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

/// The operations a graph region may contain.
///
/// A small, closed set, chosen as the intersection of what a transformer needs
/// and what the accelerator's compiler accepts on this build. Two absences are
/// deliberate:
///
/// - There is no `reciprocalSquareRoot` and no `clip`, because neither is a
///   thing a transformer graph needs to name. ``rmsNorm`` is a node in its own
///   right so that a backend with a fused form can use it and the planner has
///   one node to price rather than five.
/// - This file previously claimed a reciprocal square root was *rejected* by the
///   accelerator's compiler and that this was why ``rmsNorm`` had to be a node.
///   That was wrong: `rsqrt` is rejected only without its `epsilon` argument,
///   and the accelerator backend lowers ``rmsNorm`` through it. The conclusion
///   survives; the reason given for it did not.
///
/// The same mistake was made a second time, about ``rope``, and is now also
/// corrected: it was recorded as having no spelling because a composition
/// through `slice_by_index` was believed impossible. `slice_by_index` compiles,
/// and so does a cheaper form that needs no slicing at all.
///
/// Anything outside this set belongs to the per-operation path.
public enum GraphOperation: String, Sendable, Hashable, Codable, CaseIterable {
    case identity
    case add
    case subtract
    case multiply
    case matmul
    case softmax
    case layerNorm
    /// Present as a node rather than composed, because the obvious composition
    /// needs a reciprocal square root and that op does not compile here.
    case rmsNorm
    case reduceMean
    case exponential
    case absolute
    case relu
    case sigmoid
    case tanh
    case gelu
    case silu
    /// Rotary embedding, as `x·cos + rotate_half(x)·sin`.
    ///
    /// Takes three operands — the activation and the `cos` and `sin` tables for
    /// the positions being computed — rather than a position list, because a
    /// position is not a property of the region: the same compiled block runs at
    /// every position, so the tables are values and only the pairing and the
    /// head width are attributes.
    ///
    /// It was previously recorded here as unfusable. It is not: `rotate_half` is
    /// a fixed permutation with signs, which is a constant matrix, which is a
    /// grouped 1x1 convolution. See ``GraphAttributes/headDimension``.
    case rope

    /// Scaled dot-product attention over a ``KeyValueCache``, with grouped
    /// queries and causal masking.
    ///
    /// Three operands — this step's rotated queries, its keys and its values —
    /// and two effects that cannot be separated: the keys and values are
    /// appended to ``GraphAttributes/layerIndex``'s plane of the cache, and the
    /// queries are then reduced against everything that plane holds. They are
    /// one node because the cache is *state* rather than a value: an SSA list
    /// can order two nodes only through a value passing between them, and there
    /// is no value here to pass. Splitting them would leave the ordering to a
    /// convention that ``ComputeGraph/validate()`` could not check.
    ///
    /// **This is the node that makes a whole decode step one region.** The four
    /// terms it fuses — score, mask, softmax, weighted sum — were measured as
    /// 81.5% of a decode step when each was a separate synchronous dispatch, for
    /// work whose memory roof is under two milliseconds. Fusing them is worth
    /// nothing on its own (30 layers × a 145–193 µs round trip is 4.4–5.8 ms of
    /// *new* floor) and worth everything inside a single command buffer, which
    /// is the only arrangement this operation is meant for.
    ///
    /// The cache is not an operand and never becomes one. It is handed to
    /// ``CompiledGraph/execute(inputs:outputs:cache:)`` per call, because the
    /// same compiled region serves every sequence and a sequence is exactly what
    /// a cache is.
    case attention
}

/// Per-node parameters, kept in one struct so adding one is not a protocol
/// change.
public struct GraphAttributes: Sendable, Hashable {
    /// Epsilon for a normalisation.
    public var epsilon: Float?
    /// Axis for a reduction or a softmax; negative counts from the innermost.
    public var axis: Int?
    /// Scale applied before a softmax.
    public var scale: Float?
    /// Whether a matmul transposes its second operand. The engine's weights are
    /// stored `n` rows of `k`, so a linear projection is `A · Bᵀ` and this is
    /// normally true.
    public var transposeRight: Bool?
    /// RoPE base.
    ///
    /// Describes what a ``GraphOperation/rope`` node's `cos` and `sin` tables
    /// were built from. Carried for backends that build the tables themselves —
    /// the per-operation path does, through ``RotaryRequest`` — and for an
    /// oracle that has to reproduce the rotation independently. A backend given
    /// the tables as operands does not read it.
    public var theta: Float?

    /// RoPE pairing. Required on a ``GraphOperation/rope`` node: choosing wrong
    /// gives fluent text that ignores word order, so it is never defaulted.
    public var pairing: RotaryPairing?

    /// Width of one attention head, for a ``GraphOperation/rope`` node.
    ///
    /// Required, and not inferable: a `[1, C, 1, S]` activation carries every
    /// head on the channel axis, and the rotation is per head. `C / headDimension`
    /// heads rotate independently, which is exactly what a grouped convolution
    /// expresses.
    public var headDimension: Int?

    /// Query heads, for an ``GraphOperation/attention`` node.
    ///
    /// Carried rather than derived from the operand's width because the *query*
    /// and *key* widths differ under grouped-query attention and the node holds
    /// both; dividing either width by ``headDimension`` gives one of the two
    /// counts and no way to tell which.
    public var headCount: Int?

    /// Key/value heads, for an ``GraphOperation/attention`` node.
    ///
    /// `headCount / keyValueHeadCount` query heads share each cached plane. One
    /// for multi-query, equal to ``headCount`` for plain multi-head.
    public var keyValueHeadCount: Int?

    /// Which block's plane of the cache an ``GraphOperation/attention`` node
    /// reads and appends to.
    ///
    /// A node attribute rather than a property of the region, because a region
    /// that covers a whole model contains one attention node per block and each
    /// owns a different slice of the same cache.
    public var layerIndex: Int?

    /// Width of a right operand that is *one row*, repeated across every row of
    /// the left one.
    ///
    /// Set on the ``GraphOperation/add`` that applies a projection bias, and set
    /// **always** — including at one token, where it equals the whole operand
    /// and changes nothing. That is the point. A bias is `n` values against an
    /// `n × tokens` output, so the two coincide at a decode step and diverge at
    /// every other width; a lowering that inferred the broadcast from the
    /// operand sizes would be silently right at one token and silently wrong the
    /// first time a region covered two. Carried explicitly so a backend that
    /// cannot broadcast refuses instead, and so the coincidence is never load
    /// bearing.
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
