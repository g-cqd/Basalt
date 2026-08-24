import BasaltCore

/// The per-operation half of the lowering: exactly which MIL statements each
/// ``GraphOperation`` becomes.
///
/// Every spelling here was accepted by the compiler on build 26A5388g and, where
/// it produces numbers rather than a shape, checked against a double-precision
/// reference. The ones that look redundant are not: `silu` is two statements
/// because there is no `silu` op, `layer_norm` cannot take its own gain, and a
/// projection over `[1, C, 1, S]` is a convolution because `matmul` rejects a
/// rank-4 operand.
///
/// ``GraphOperation/rope`` lives in `MILLowering+Rotary.swift`, because the
/// reason it is spelled the way it is takes more explaining than it does
/// statements.
extension MILLowering {
    /// The constants an operation reads, with the shape each must be declared
    /// at.
    ///
    /// Separate from emission because the weights blob has to be packed before
    /// any `BLOBFILE` offset exists, and packing needs every constant's size.
    ///
    /// - Complexity: O(*operands*).
    func constantDimensions(of node: GraphNode) throws(EngineError) -> [ConstantUse] {
        let output = try layout(of: node.output.name)
        if node.operation == .rope { return try rotaryConstants(of: node) }
        if node.operation == .matmul {
            guard node.inputs.count == 2 else {
                throw refusal("matmul \(node.output.name) takes two operands")
            }
            guard constant(node.inputs[1]) != nil else { return [] }
            return [ConstantUse(name: node.inputs[1], dimensions: try matmulPlan(node).weight)]
        }
        var uses: [ConstantUse] = []
        for name in node.inputs {
            guard let view = constant(name) else { continue }
            guard let dimensions = output.broadcastDimensions(forConstantWith: view.elementCount)
            else {
                throw refusal(
                    "constant \(name) has \(view.elementCount) elements and cannot broadcast "
                        + "against \(ANETensorLayout.milShape(output.milDimensions)). A "
                        + "per-channel vector must be declared "
                        + "\(ANEGraphConstraints.channelBroadcastDimensions); "
                        + "[C] and [1, C] are rejected at compile")
            }
            uses.append(ConstantUse(name: name, dimensions: dimensions))
        }
        return uses
    }

    /// Emits one node.
    ///
    /// - Complexity: O(*operands*); at most five statements for any one node,
    ///   plus the literal constants a form needs, which are declared once for
    ///   the whole region however many nodes read them.
    mutating func emit(_ node: GraphNode) throws(EngineError) {
        let output = try layout(of: node.output.name)
        let result = emitter.symbols.identifier(for: node.output.name)
        switch node.operation {
        case .identity: try unary("identity", node, result, output)
        case .relu: try unary("relu", node, result, output)
        case .sigmoid: try unary("sigmoid", node, result, output)
        case .tanh: try unary("tanh", node, result, output)
        case .exponential: try unary("exp", node, result, output)
        case .absolute: try unary("abs", node, result, output)
        case .add: try binary("add", node, result, output)
        case .subtract: try binary("sub", node, result, output)
        case .multiply: try binary("mul", node, result, output)
        case .gelu: try emitGelu(node, result, output)
        case .silu: try emitSilu(node, result, output)
        case .matmul: try emitMatmul(node, result, output)
        case .softmax: try emitSoftmax(node, result, output)
        case .reduceMean: try emitReduceMean(node, result, output)
        case .layerNorm: try emitLayerNorm(node, result, output)
        case .rmsNorm: try emitRMSNorm(node, result, output)
        case .rope: try emitRope(node, result, output)
        // Refused rather than spelled, for a reason that is about residency
        // rather than about arithmetic: this node holds a key/value cache and
        // this backend's boundary streams every value per evaluate. See
        // ``ANEGraphConstraints/supportedOperations``. The planner never sends
        // one here — the operation is absent from that set — so this arm exists
        // to keep the switch exhaustive and to say why if someone compiles a
        // region by hand.
        case .attention:
            throw refusal(ANEGraphConstraints.unsupportedReason(for: .attention))
        }
    }

    // MARK: - Elementwise

    private mutating func unary(
        _ name: String, _ node: GraphNode, _ result: String, _ output: ANETensorLayout
    ) throws(EngineError) {
        guard node.inputs.count == 1 else {
            throw refusal("\(node.operation.rawValue) \(node.output.name) takes one operand")
        }
        let x = try operand(node.inputs[0])
        emitter.operation(name, result: result, dimensions: output.milDimensions, arguments: [("x", x)])
    }

    private mutating func binary(
        _ name: String, _ node: GraphNode, _ result: String, _ output: ANETensorLayout
    ) throws(EngineError) {
        guard node.inputs.count == 2 else {
            throw refusal("\(node.operation.rawValue) \(node.output.name) takes two operands")
        }
        let x = try operand(node.inputs[0])
        let y = try operand(node.inputs[1])
        emitter.operation(
            name, result: result, dimensions: output.milDimensions,
            arguments: [("x", x), ("y", y)])
    }

    /// `gelu(mode=…, x=…)`.
    ///
    /// `TANH_APPROXIMATION` rather than `EXACT`: both compile, and the tanh form
    /// is what the fused-block measurement at 3411 GFLOP/s used.
    private mutating func emitGelu(
        _ node: GraphNode, _ result: String, _ output: ANETensorLayout
    ) throws(EngineError) {
        guard node.inputs.count == 1 else {
            throw refusal("gelu \(node.output.name) takes one operand")
        }
        let x = try operand(node.inputs[0])
        let mode = emitter.stringConstant("TANH_APPROXIMATION", stem: "gelu_mode")
        emitter.operation(
            "gelu", result: result, dimensions: output.milDimensions,
            arguments: [("mode", mode), ("x", x)])
    }

    /// `x * sigmoid(x)`. There is no `silu` op, so it is two statements.
    private mutating func emitSilu(
        _ node: GraphNode, _ result: String, _ output: ANETensorLayout
    ) throws(EngineError) {
        guard node.inputs.count == 1 else {
            throw refusal("silu \(node.output.name) takes one operand")
        }
        let x = try operand(node.inputs[0])
        let gate = emitter.symbols.temporary("\(node.output.name)_gate")
        emitter.operation(
            "sigmoid", result: gate, dimensions: output.milDimensions, arguments: [("x", x)])
        emitter.operation(
            "mul", result: result, dimensions: output.milDimensions,
            arguments: [("x", x), ("y", gate)])
    }

    // MARK: - Projection

    /// How a `matmul` node has to be spelled for the shapes it connects.
    struct MatmulPlan {
        /// Which of the four spellings a `matmul` node becomes.
        enum Form {
            /// A projection over `[1, C, 1, S]`: a 1x1 convolution.
            case convolution
            /// A genuinely two-dimensional `[M, K]` by `[N, K]`.
            case matrix
            /// Attention scores: two `[1, C, 1, S]` values contracted over the
            /// channel axis into `[Sq, Sk]`.
            case scores
            /// Attention's weighted values: `[Sq, Sk]` against a `[1, C, 1, Sk]`
            /// value, back into `[1, C, 1, Sq]`.
            case context
        }

        let form: Form
        /// Declared shape of the weight constant, when there is one.
        let weight: [Int]
        /// `transpose_y`, meaningless for the convolution form.
        let transposeRight: Bool
    }

    /// Chooses among the four spellings a `matmul` node can take.
    ///
    /// **The choice is the performance.** A projection over `[1, C, 1, S]` is a
    /// 1x1 convolution — that is the form that measured 9534 GFLOP/s with its
    /// weights resident, and `matmul` refuses a rank-4 operand outright. A
    /// genuinely two-dimensional region uses `matmul`, which measured about 15%
    /// slower on the same arithmetic.
    ///
    /// Both weight-bearing forms read the engine's weight layout — `n` rows of
    /// `k`, innermost `k` — without repacking: a convolution kernel is
    /// `[Cout, Cin, 1, 1]` and a transposed `matmul` right operand is `[N, K]`,
    /// and those are the same bytes in the same order.
    ///
    /// The other two are attention's own contractions, where the right operand
    /// is a value rather than a weight. They are the reason this returns a form
    /// rather than a flag; see `MILLowering+Attention.swift`.
    ///
    /// - Complexity: O(1).
    func matmulPlan(_ node: GraphNode) throws(EngineError) -> MatmulPlan {
        let output = try layout(of: node.output.name)
        let input = try layout(of: node.inputs[0])
        let right = valueLayout(of: node.inputs[1])
        let transposeRight = node.attributes.transposeRight ?? true
        switch (input, output, right) {
        case (.channelSequence(let inputChannels, let inputSequence),
              .channelSequence(let outputChannels, let outputSequence), nil):
            guard inputSequence == outputSequence else {
                throw refusal(
                    "matmul \(node.output.name): a 1x1 convolution keeps the sequence length, "
                        + "but \(inputSequence) becomes \(outputSequence)")
            }
            guard transposeRight else {
                throw refusal(
                    "matmul \(node.output.name): a convolution kernel is [Cout, Cin, 1, 1], so "
                        + "the weight is always read transposed; transposeRight false would need "
                        + "a transpose this lowering does not emit")
            }
            return MatmulPlan(
                form: .convolution, weight: [outputChannels, inputChannels, 1, 1],
                transposeRight: true)
        case (.matrix(let rows, let inner), .matrix(let outputRows, let columns), _):
            guard rows == outputRows else {
                throw refusal(
                    "matmul \(node.output.name): row count \(rows) becomes \(outputRows)")
            }
            return MatmulPlan(
                form: .matrix, weight: transposeRight ? [columns, inner] : [inner, columns],
                transposeRight: transposeRight)
        case (.channelSequence, .matrix, .channelSequence),
             (.matrix, .channelSequence, .channelSequence):
            return try attentionPlan(node, input: input, output: output, right: right)
        default:
            throw refusal(
                "matmul \(node.output.name): "
                    + "\(ANETensorLayout.milShape(input.milDimensions)) to "
                    + "\(ANETensorLayout.milShape(output.milDimensions)) is neither a 1x1 "
                    + "convolution over [1, C, 1, S], nor a two-dimensional matmul, nor one of "
                    + "attention's two contractions; rank-3 matmul is unverified on build "
                    + "\(ANEGraphConstraints.verifiedBuild)")
        }
    }

    private mutating func emitMatmul(
        _ node: GraphNode, _ result: String, _ output: ANETensorLayout
    ) throws(EngineError) {
        guard node.inputs.count == 2 else {
            throw refusal("matmul \(node.output.name) takes two operands")
        }
        let plan = try matmulPlan(node)
        let x = try operand(node.inputs[0])
        let weight = try operand(node.inputs[1])
        switch plan.form {
        case .convolution:
            let padType = emitter.stringConstant("valid", stem: "conv_pad_type")
            let strides = emitter.int32VectorConstant([1, 1], stem: "conv_strides")
            let padding = emitter.int32VectorConstant([0, 0, 0, 0], stem: "conv_pad")
            let dilations = emitter.int32VectorConstant([1, 1], stem: "conv_dilations")
            let groups = emitter.int32Constant(1, stem: "conv_groups")
            emitter.operation(
                "conv", result: result, dimensions: output.milDimensions,
                arguments: [
                    ("dilations", dilations), ("groups", groups), ("pad", padding),
                    ("pad_type", padType), ("strides", strides), ("weight", weight), ("x", x),
                ])
        case .matrix:
            let transposeX = emitter.boolConstant(false, stem: "matmul_transpose_x")
            let transposeY = emitter.boolConstant(plan.transposeRight, stem: "matmul_transpose_y")
            emitter.operation(
                "matmul", result: result, dimensions: output.milDimensions,
                arguments: [
                    ("transpose_x", transposeX), ("transpose_y", transposeY), ("x", x),
                    ("y", weight),
                ])
        case .scores, .context:
            try emitAttention(node, result, output, form: plan.form)
        }
    }

    // MARK: - Reductions and normalisations

    private mutating func emitSoftmax(
        _ node: GraphNode, _ result: String, _ output: ANETensorLayout
    ) throws(EngineError) {
        guard node.inputs.count == 1 else {
            throw refusal("softmax \(node.output.name) takes one operand")
        }
        var x = try operand(node.inputs[0])
        if let scale = node.attributes.scale, scale != 1 {
            let factor = try emitter.floatConstant(
                scale, type: "fp16", stem: "\(node.output.name)_scale")
            let scaled = emitter.symbols.temporary("\(node.output.name)_scaled")
            emitter.operation(
                "mul", result: scaled, dimensions: output.milDimensions,
                arguments: [("x", x), ("y", factor)])
            x = scaled
        }
        let axis = try Self.milAxis(node.attributes.axis, layout: output, of: node.output.name)
        let axisConstant = emitter.int32Constant(axis, stem: "softmax_axis")
        emitter.operation(
            "softmax", result: result, dimensions: output.milDimensions,
            arguments: [("axis", axisConstant), ("x", x)])
    }

    private mutating func emitReduceMean(
        _ node: GraphNode, _ result: String, _ output: ANETensorLayout
    ) throws(EngineError) {
        guard node.inputs.count == 1 else {
            throw refusal("reduceMean \(node.output.name) takes one operand")
        }
        let input = try layout(of: node.inputs[0])
        let axis = try Self.milAxis(node.attributes.axis, layout: input, of: node.output.name)
        var reduced = input.milDimensions
        reduced[axis] = 1
        guard reduced == output.milDimensions else {
            throw refusal(
                "reduceMean \(node.output.name): reducing axis \(axis) of "
                    + "\(ANETensorLayout.milShape(input.milDimensions)) gives "
                    + "\(ANETensorLayout.milShape(reduced)), not "
                    + "\(ANETensorLayout.milShape(output.milDimensions)). This lowering always "
                    + "keeps dimensions, because dropping one can produce a rank the hardware "
                    + "refuses")
        }
        let x = try operand(node.inputs[0])
        emitter.operation(
            "reduce_mean", result: result, dimensions: output.milDimensions,
            arguments: [
                ("axes", emitter.int32VectorConstant([axis], stem: "reduce_axes")),
                ("keep_dims", emitter.boolConstant(true, stem: "keep_dims")), ("x", x),
            ])
    }

    /// `layer_norm`, then the affine terms as separate statements.
    ///
    /// The compiler rejects a `gamma=` operand at `[C]`, `[1, C, 1, 1]` and
    /// `[C, 1, 1]` alike, so an affine normalisation cannot be one op here
    /// however it is shaped.
    private mutating func emitLayerNorm(
        _ node: GraphNode, _ result: String, _ output: ANETensorLayout
    ) throws(EngineError) {
        guard (1...3).contains(node.inputs.count) else {
            throw refusal("layerNorm \(node.output.name) takes x, and optionally a gain and bias")
        }
        let x = try operand(node.inputs[0])
        let axis = try Self.milAxis(node.attributes.axis, layout: output, of: node.output.name)
        let epsilon = try emitter.floatConstant(
            node.attributes.epsilon ?? 1e-5, type: "fp32", stem: "\(node.output.name)_epsilon")
        let hasAffine = node.inputs.count > 1
        let normalised =
            hasAffine ? emitter.symbols.temporary("\(node.output.name)_norm") : result
        emitter.operation(
            "layer_norm", result: normalised, dimensions: output.milDimensions,
            arguments: [
                ("axes", emitter.int32VectorConstant([axis], stem: "norm_axes")),
                ("epsilon", epsilon), ("x", x),
            ])
        guard hasAffine else { return }
        let gain = try operand(node.inputs[1])
        let scaled =
            node.inputs.count == 3 ? emitter.symbols.temporary("\(node.output.name)_scaled") : result
        emitter.operation(
            "mul", result: scaled, dimensions: output.milDimensions,
            arguments: [("x", normalised), ("y", gain)])
        guard node.inputs.count == 3 else { return }
        emitter.operation(
            "add", result: result, dimensions: output.milDimensions,
            arguments: [("x", scaled), ("y", try operand(node.inputs[2]))])
    }

    /// `x * rsqrt(mean(x²) + ε) * gain`, in five statements.
    ///
    /// **The epsilon is what makes this compile.** `rsqrt(x=…)` is rejected;
    /// `rsqrt(epsilon=…, x=…)` is accepted and correct to a worst relative error
    /// of 8.8e-4 against a double-precision reference. The prior note that
    /// "rsqrt is rejected, which is why rmsNorm is a node rather than a
    /// composition" had the arity wrong, not the op.
    ///
    /// Keeping ``GraphOperation/rmsNorm`` a node is still right, for the
    /// ordinary reason: the graph stays five times smaller and the planner
    /// prices one node instead of five.
    private mutating func emitRMSNorm(
        _ node: GraphNode, _ result: String, _ output: ANETensorLayout
    ) throws(EngineError) {
        guard (1...2).contains(node.inputs.count) else {
            throw refusal("rmsNorm \(node.output.name) takes x and optionally a gain")
        }
        let x = try operand(node.inputs[0])
        let axis = try Self.milAxis(node.attributes.axis, layout: output, of: node.output.name)
        var reduced = output.milDimensions
        reduced[axis] = 1

        let squared = emitter.symbols.temporary("\(node.output.name)_squared")
        emitter.operation(
            "mul", result: squared, dimensions: output.milDimensions,
            arguments: [("x", x), ("y", x)])
        let mean = emitter.symbols.temporary("\(node.output.name)_meanSquare")
        emitter.operation(
            "reduce_mean", result: mean, dimensions: reduced,
            arguments: [
                ("axes", emitter.int32VectorConstant([axis], stem: "norm_axes")),
                ("keep_dims", emitter.boolConstant(true, stem: "keep_dims")), ("x", squared),
            ])
        let inverse = emitter.symbols.temporary("\(node.output.name)_inverseRoot")
        let epsilon = try emitter.floatConstant(
            node.attributes.epsilon ?? 1e-5, type: "fp32", stem: "\(node.output.name)_epsilon")
        emitter.operation(
            "rsqrt", result: inverse, dimensions: reduced,
            arguments: [("epsilon", epsilon), ("x", mean)])
        let hasGain = node.inputs.count == 2
        let normalised =
            hasGain ? emitter.symbols.temporary("\(node.output.name)_norm") : result
        emitter.operation(
            "mul", result: normalised, dimensions: output.milDimensions,
            arguments: [("x", x), ("y", inverse)])
        guard hasGain else { return }
        emitter.operation(
            "mul", result: result, dimensions: output.milDimensions,
            arguments: [("x", normalised), ("y", try operand(node.inputs[1]))])
    }
}
