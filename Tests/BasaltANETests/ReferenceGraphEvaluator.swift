import BasaltBackends
import BasaltCore

import struct Foundation.Data
import func Foundation.exp
import func Foundation.tanh

/// Evaluates a ``ComputeGraph`` the slow, obvious way, so a compiled region has
/// something independent to be wrong against.
///
/// **The layout bridge, which is the part worth reading.** The accelerator's
/// activation layout is `[1, C, 1, S]`: the model width lives on the channel
/// axis and the *token* index is the contiguous one, so the bytes are `C` rows
/// of `S`. Every primitive in this engine takes the opposite convention —
/// `m` rows of `k` with the reduction axis contiguous, which for a transformer
/// means `S` rows of `C`.
///
/// The two are transposes of each other. This evaluator holds values in the
/// engine's convention, indexed `[token][channel]`, and the tests transpose on
/// the way in and out. Anyone using this backend for real has to do the same,
/// and getting it wrong produces output that is the right shape and wrong.
///
/// Where a ``ComputeBackend`` primitive exists — projection, RMS normalisation,
/// softmax, gated activation — the work goes through ``ReferenceBackend``, so
/// the comparison is genuinely against the package's oracle. The elementwise
/// operations have no primitive and are written here as their definitions in
/// `Double`, which is a stronger check than reusing an implementation would be.
struct ReferenceGraphEvaluator {
    let backend = ReferenceBackend()

    /// Absolute position of each token, for a ``GraphOperation/rope``.
    ///
    /// Held here rather than read out of the graph because a position is not a
    /// property of a region — the compiled thing takes `cos` and `sin` as
    /// values. The oracle deliberately does **not** use those tables: it builds
    /// its own from `theta`, the pairing and these positions, so a wrong table
    /// on the accelerator's side is a disagreement rather than a shared mistake.
    var positions: [Int] = []

    /// A value in flight: `sequence` rows of `channels`.
    typealias Matrix = [[Double]]

    /// Runs every node in order.
    ///
    /// `inputs`: one matrix per graph input, `[token][channel]`.
    /// - Returns: one matrix per graph output.
    /// - Complexity: O(*nodes* · *tokens* · *channels²*) — it is an oracle, not
    ///   a backend.
    func evaluate(
        _ graph: ComputeGraph, inputs: [String: Matrix]
    ) throws -> [String: Matrix] {
        var values = inputs
        for node in graph.nodes {
            values[node.output.name] = try apply(node, graph: graph, values: values)
        }
        var results: [String: Matrix] = [:]
        for output in graph.outputs {
            results[output.name] = values[output.name]
        }
        return results
    }

    private func apply(
        _ node: GraphNode, graph: ComputeGraph, values: [String: Matrix]
    ) throws -> Matrix {
        func operand(_ index: Int) throws -> Matrix {
            guard let value = values[node.inputs[index]] else {
                throw EngineError.missingTensor(name: node.inputs[index])
            }
            return value
        }
        switch node.operation {
            case .identity: return try operand(0)
            case .relu: return try map(operand(0)) { Swift.max($0, 0) }
            case .sigmoid: return try map(operand(0)) { 1 / (1 + Foundation.exp(-$0)) }
            case .tanh: return try map(operand(0)) { Foundation.tanh($0) }
            case .exponential: return try map(operand(0)) { Foundation.exp($0) }
            case .absolute: return try map(operand(0)) { Swift.abs($0) }
            case .add: return try combine(operand(0), try operand(1), +)
            case .subtract: return try combine(operand(0), try operand(1), -)
            case .multiply: return try combine(operand(0), try operand(1), *)
            case .gelu, .geluTanh:
                // The tanh approximation, matching what the lowering emits.
                return try map(operand(0)) { value in
                    let inner = 0.797_884_560_802_865_4 * (value + 0.044_715 * value * value * value)
                    return 0.5 * value * (1 + Foundation.tanh(inner))
                }
            case .silu:
                return try activation(operand(0), gate: nil, kind: .silu)
            case .matmul:
                // A weight on the right is a projection; a value on the right is one
                // of attention's two contractions.
                guard graph.constants[node.inputs[1]] != nil else {
                    return try contract(
                        operand(0), try operand(1),
                        transposeRight: node.attributes.transposeRight ?? true)
                }
                return try project(operand(0), weightName: node.inputs[1], graph: graph, node: node)
            case .rmsNorm:
                let gain = node.inputs.count > 1 ? graph.constants[node.inputs[1]] : nil
                return try normalise(
                    operand(0), gain: gain, epsilon: node.attributes.epsilon ?? 1e-5)
            case .softmax:
                return try softmax(operand(0), scale: node.attributes.scale ?? 1)
            case .layerNorm:
                var result = try layerNorm(operand(0), epsilon: node.attributes.epsilon ?? 1e-5)
                if node.inputs.count > 1, let gain = graph.constants[node.inputs[1]] {
                    let values = try Self.unpack(gain)
                    result = result.map { row in row.indices.map { row[$0] * values[$0] } }
                }
                if node.inputs.count > 2, let bias = graph.constants[node.inputs[2]] {
                    let values = try Self.unpack(bias)
                    result = result.map { row in row.indices.map { row[$0] + values[$0] } }
                }
                return result
            case .reduceMean:
                return try operand(0).map { row in [row.reduce(0, +) / Double(row.count)] }
            case .rope:
                return try rotate(operand(0), node: node)
            case .attention:
                // Deliberately not evaluated here. This oracle judges regions the
                // accelerator compiles, and that node is absent from
                // ``ANEGraphConstraints/supportedOperations`` because it owns a
                // key/value cache — state, which this evaluator has no notion of.
                // The GPU's own suite checks it against ``ReferenceBackend`` over a
                // real cache.
                throw EngineError.unsupportedOperation(
                    backend: "reference.graph", operation: "attention holds a key/value cache")
            case .convolution, .l2Norm, .deltaRule, .querySplit, .moeRouter, .moeGatherMatmul, .moeCombine:
                throw EngineError.unsupportedOperation(
                    backend: "reference.graph",
                    operation: "\(node.operation.rawValue) belongs to a block with recurrent or MoE state")
        }
    }

    // MARK: - Primitives routed through the oracle backend

    /// `output = input · weightsᵀ`, through ``ReferenceBackend/matrixMultiply(_:into:)``.
    private func project(
        _ input: Matrix, weightName: String, graph: ComputeGraph, node: GraphNode
    ) throws -> Matrix {
        guard let weights = graph.constants[weightName] else {
            throw EngineError.missingTensor(name: weightName)
        }
        let inner = input.first?.count ?? 0
        let columns = weights.elementCount / Swift.max(inner, 1)
        let inputView = try Self.view(input, name: "activation")
        let reshaped = try TensorDescriptor(
            name: weightName, shape: try TensorShape([inner, columns]),
            quantisation: weights.quantisation, dataOffset: 0)
        let weightView = try TensorView(descriptor: reshaped, bytes: weights.bytes)
        let request = try MatrixMultiplyRequest(input: inputView, weights: weightView)
        var output = MutableTensor(dataType: .float32, shape: request.outputShape)
        try backend.matrixMultiply(request, into: &output)
        return Self.matrix(try output.toFloat32Array(), rows: input.count, columns: columns)
    }

    /// `input · other` or `input · otherᵀ`, through the same oracle projection.
    ///
    /// Attention's scores are `q · kᵀ` and its weighted values are `attn · V`,
    /// so the two differ only in whether the right operand is transposed first.
    /// Routing both through ``ReferenceBackend/matrixMultiply(_:into:)`` — whose
    /// native form is `m` rows of `k` against `n` rows of `k` — means the
    /// untransposed case transposes here, explicitly, where it can be read.
    private func contract(
        _ input: Matrix, _ other: Matrix, transposeRight: Bool
    ) throws -> Matrix {
        let rows = other.count
        let columns = other.first?.count ?? 0
        let right =
            transposeRight
            ? other
            : (0 ..< columns).map { column in (0 ..< rows).map { other[$0][column] } }
        let request = try MatrixMultiplyRequest(
            input: try Self.view(input, name: "left"),
            weights: try Self.view(right, name: "right"))
        var output = MutableTensor(dataType: .float32, shape: request.outputShape)
        try backend.matrixMultiply(request, into: &output)
        return Self.matrix(
            try output.toFloat32Array(), rows: input.count, columns: right.count)
    }

    private func normalise(
        _ input: Matrix, gain: TensorView?, epsilon: Float
    ) throws -> Matrix {
        let request = try NormalisationRequest(
            input: try Self.view(input, name: "activation"), gain: gain, epsilon: epsilon)
        var output = MutableTensor(
            dataType: .float32, shape: try TensorShape([request.rowLength, input.count]))
        try backend.rmsNorm(request, into: &output)
        return Self.matrix(
            try output.toFloat32Array(), rows: input.count, columns: request.rowLength)
    }

    /// Rotary embedding, through ``ReferenceBackend/rotaryEmbedding(_:into:)``.
    ///
    /// The oracle rebuilds the rotation from `theta` and ``positions`` with its
    /// own `powf`/`cosf`/`sinf`, and never looks at the `cos` and `sin` operands
    /// the graph carries. So this disagrees unless the tables the caller
    /// uploaded, the constant rotation the lowering generated, the grouped
    /// convolution and the pairing all say the same thing.
    private func rotate(_ input: Matrix, node: GraphNode) throws -> Matrix {
        guard let pairing = node.attributes.pairing,
            let headDimension = node.attributes.headDimension
        else {
            throw EngineError.malformedField("rope needs a pairing and a headDimension")
        }
        let channels = input.first?.count ?? 0
        guard positions.count == input.count else {
            throw EngineError.shapeMismatch(expected: [input.count], actual: [positions.count])
        }
        let request = try RotaryRequest(
            input: try Self.view(input, name: "activation"), headDimension: headDimension,
            headCount: channels / Swift.max(headDimension, 1), positions: positions,
            theta: node.attributes.theta ?? 10000, pairing: pairing)
        var output = MutableTensor(
            dataType: .float32, shape: try TensorShape([channels, input.count]))
        try backend.rotaryEmbedding(request, into: &output)
        return Self.matrix(try output.toFloat32Array(), rows: input.count, columns: channels)
    }

    private func softmax(_ input: Matrix, scale: Float) throws -> Matrix {
        let request = try SoftmaxRequest(
            input: try Self.view(input, name: "scores"), scale: scale)
        var output = MutableTensor(
            dataType: .float32, shape: try TensorShape([request.rowLength, input.count]))
        try backend.softmax(request, into: &output)
        return Self.matrix(
            try output.toFloat32Array(), rows: input.count, columns: request.rowLength)
    }

    private func activation(
        _ input: Matrix, gate: TensorView?, kind: ActivationFunction
    ) throws -> Matrix {
        let request = try ActivationRequest(
            input: try Self.view(input, name: "activation"), gate: gate, kind: kind)
        let columns = input.first?.count ?? 0
        var output = MutableTensor(
            dataType: .float32, shape: try TensorShape([columns, input.count]))
        try backend.activation(request, into: &output)
        return Self.matrix(try output.toFloat32Array(), rows: input.count, columns: columns)
    }

    /// Layer normalisation written out, because no primitive computes it.
    private func layerNorm(_ input: Matrix, epsilon: Float) throws -> Matrix {
        input.map { row in
            let mean = row.reduce(0, +) / Double(row.count)
            let variance = row.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(row.count)
            let scale = 1 / (variance + Double(epsilon)).squareRoot()
            return row.map { ($0 - mean) * scale }
        }
    }

    // MARK: - Plumbing

    private func map(_ input: Matrix, _ transform: (Double) -> Double) -> Matrix {
        input.map { $0.map(transform) }
    }

    private func combine(
        _ left: Matrix, _ right: Matrix, _ operation: (Double, Double) -> Double
    ) -> Matrix {
        left.indices.map { row in
            left[row].indices
                .map { column in
                    // Broadcast a single-column operand across the row, which is
                    // what a reduced mean produces.
                    let other = right[row].count == 1 ? right[row][0] : right[row][column]
                    return operation(left[row][column], other)
                }
        }
    }

    /// A constant's values as `Double`, through the package's own dequantiser
    /// so the oracle cannot disagree with it about a packing.
    static func unpack(_ view: TensorView) throws -> [Double] {
        var buffer = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &buffer)
        return try buffer.toFloat32Array().map(Double.init)
    }

    /// An fp32 ``TensorView`` over `matrix`, in the engine's row-major layout.
    static func view(_ matrix: Matrix, name: String) throws -> TensorView {
        let columns = matrix.first?.count ?? 0
        var data = Data(capacity: matrix.count * columns * 4)
        for row in matrix {
            for value in row {
                let pattern = Float(value).bitPattern
                for byte in 0 ..< 4 { data.append(UInt8(truncatingIfNeeded: pattern >> (8 * byte))) }
            }
        }
        let descriptor = try TensorDescriptor(
            name: name, shape: try TensorShape([columns, matrix.count]),
            quantisation: .none(.float32), dataOffset: 0)
        return try TensorView(descriptor: descriptor, bytes: data)
    }

    private static func matrix(_ flat: [Float], rows: Int, columns: Int) -> Matrix {
        (0 ..< rows)
            .map { row in
                (0 ..< columns).map { Double(flat[row * columns + $0]) }
            }
    }
}
