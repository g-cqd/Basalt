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
    /// `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))` — Gemma 2/3/4, GPT-2, Falcon.
    case geluTanh
    case silu
    /// `x·cos + rotate_half(x)·sin`. Takes `cos`/`sin` as operands, not a position list — the same compiled block runs at every position, so positions can't be region attributes.
    case rope

    /// Fused into one node because the cache is state, not a value — an SSA list can only order two nodes through a value passing between them, and splitting append-then-read would leave the ordering unchecked by `validate()`. The cache itself is never an operand; it's passed per-call to `execute`, since one compiled region serves every sequence.
    case attention

    /// A short depthwise causal convolution then SiLU over a gated delta-net block's `q | k | v` channels, taking the tap weights as its second operand. State, like the attention node's cache, is not an operand: the history lives in the cache's recurrent state (`recurrentSlot`), is read and rewritten by this node, and so can't be expressed by an SSA value passing between two nodes.
    case convolution

    /// Per-head `x / sqrt(Σx² + ε)` over the query and key channels at the front of each row of a convolution's output; the query half is also scaled by `scale`. Reads rows of the convolution's full width (`linearGeometry.convolutionChannels`) and writes only the `2 · keyWidth` it normalised.
    case l2Norm

    /// The gated delta-rule recurrence of one block: `S ← S·exp(g); d ← (v − S·k)·β; S ← S + d⊗k; o ← S·q`, for every value head and every token of the chunk, in token order. Rewrites the block's delta state in the cache (`recurrentSlot`), as the attention node rewrites its keys and values.
    case deltaRule

    /// One half of a gated attention block's query projection — `[query | gate]` per head, head after head — as an ordinary `[heads · headDimension, tokens]` activation; `part` says which half.
    case querySplit, moeRouter, moeGatherMatmul, moeCombine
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

    /// On a `rope` node: how many leading elements of each head turn, paired element `i` with `i + rotaryDimension / 2`; the rest of the head passes through. Absent means the whole head, so every existing node is unchanged.
    public var rotaryDimension: Int?

    /// On a `querySplit` node: 0 for the queries, 1 for the gate.
    public var part: Int?

    /// Which linear-attention block's recurrent state a `convolution` or `deltaRule` node reads and rewrites — the block's index among the *linear* blocks, not among all blocks, as `ArchitectureMetadata.recurrentSlot(ofLayer:)` counts it.
    public var recurrentSlot: Int?

    /// The block's shape, carried whole because a convolution, a normalisation and a recurrence all need parts of it and a lowering that restated each part could disagree with itself.
    public var linearGeometry: LinearAttentionGeometry?

    /// On an `attention` node: `true` for bidirectional encoder attention (BERT, ModernBERT, Nomic, BGE) where every
    /// query row attends to all `length` keys in the window rather than masking `k > q + causalOffset`. `nil` / `false`
    /// preserves causal decoder masking.
    public var isBidirectional: Bool?

    /// On an `attention` node: local sliding-window width (`nil` / `0` for full causal context).
    public var slidingWindow: Int?

    /// On an `attention` node: `true` when this layer reuses an earlier layer's KV cache slot without appending
    /// its own keys/values (e.g. Gemma 4 `shared_kv_layers`).
    public var readsSharedCache: Bool?

    /// On an `attention` node: Flash-Decoding split-K partition count (`> 1` partitions the KV ring across
    /// `flashDecodeSplits` threadgroups per `(head, token)` for long-context decode on float16/float32 caches).
    public var flashDecodeSplits: Int?
    /// `true` when the target KV cache uses quantised KIVI/TurboQuant storage (4-bit/2-bit) rather than float16/float32.
    public var kvCacheIsQuantised: Bool?
    /// `true` when the target KV cache uses TurboQuant (`.tq4`/`.tq2`) storage (enables tiled `attention_flash_tq{4,2}`).
    public var kvCacheIsTurboQuant: Bool?
    public var topK: Int?
    public var inputIsPerPair: Bool?

    public init(
        epsilon: Float? = nil, axis: Int? = nil, scale: Float? = nil,
        transposeRight: Bool? = nil, theta: Float? = nil, pairing: RotaryPairing? = nil,
        headDimension: Int? = nil, headCount: Int? = nil, keyValueHeadCount: Int? = nil,
        layerIndex: Int? = nil, rowLength: Int? = nil, rotaryDimension: Int? = nil,
        part: Int? = nil, recurrentSlot: Int? = nil, linearGeometry: LinearAttentionGeometry? = nil,
        isBidirectional: Bool? = nil, slidingWindow: Int? = nil, readsSharedCache: Bool? = nil,
        flashDecodeSplits: Int? = nil, kvCacheIsQuantised: Bool? = nil,
        kvCacheIsTurboQuant: Bool? = nil, topK: Int? = nil, inputIsPerPair: Bool? = nil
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
        self.rotaryDimension = rotaryDimension
        self.part = part
        self.recurrentSlot = recurrentSlot
        self.linearGeometry = linearGeometry
        self.isBidirectional = isBidirectional
        self.slidingWindow = slidingWindow
        self.readsSharedCache = readsSharedCache
        (self.flashDecodeSplits, self.kvCacheIsQuantised, self.kvCacheIsTurboQuant) = (
            flashDecodeSplits, kvCacheIsQuantised, kvCacheIsTurboQuant
        )
        (self.topK, self.inputIsPerPair) = (topK, inputIsPerPair)
    }
}
