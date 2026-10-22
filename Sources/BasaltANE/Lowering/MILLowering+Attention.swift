import BasaltCore

/// All three ops verified accepted on build 26A5388g, including matmul with two liveins (needed nowhere else); scores were checked against a hand-summed reference.
extension MILLowering {
    func attentionPlan(
        _ node: GraphNode, input: ANETensorLayout, output: ANETensorLayout,
        right: ANETensorLayout?
    ) throws(EngineError) -> MatmulPlan {
        let transposeRight = node.attributes.transposeRight ?? true
        switch (input, output, right) {
            // scores = q · kᵀ needs transposeRight true, but channel-major storage means it is spelled transpose_x=true/transpose_y=false — the inversion this comment exists for.
            case (
                .channelSequence(let queryChannels, let queries),
                .matrix(let outputRows, let outputColumns),
                .channelSequence(let keyChannels, let keys)?
            ):
                guard queryChannels == keyChannels else {
                    throw refusal(
                        "matmul \(node.output.name): attention scores contract over the channel axis, "
                            + "but the two operands are \(queryChannels) and \(keyChannels) wide")
                }
                guard outputRows == queries, outputColumns == keys else {
                    throw refusal(
                        "matmul \(node.output.name): scores over \(queries) queries and \(keys) keys "
                            + "are [\(queries), \(keys)], not "
                            + "\(ANETensorLayout.milShape(output.milDimensions))")
                }
                guard transposeRight else {
                    throw refusal(
                        "matmul \(node.output.name): attention scores are q · kᵀ, so transposeRight "
                            + "is true; false would contract over the token axis instead")
                }
                return MatmulPlan(form: .scores, weight: [], transposeRight: true)

            // context = attn · V needs transposeRight false — attn is Sq rows of Sk and V is Sk rows of C, so the contraction is over the inner index of both, not a shared trailing one.
            case (
                .matrix(let rows, let inner),
                .channelSequence(let outputChannels, let outputSequence),
                .channelSequence(let valueChannels, let values)?
            ):
                guard inner == values else {
                    throw refusal(
                        "matmul \(node.output.name): attention weights are over \(inner) keys but the "
                            + "values hold \(values)")
                }
                guard outputChannels == valueChannels, outputSequence == rows else {
                    throw refusal(
                        "matmul \(node.output.name): \(rows) queries against \(valueChannels)-wide "
                            + "values give [1, \(valueChannels), 1, \(rows)], not "
                            + "\(ANETensorLayout.milShape(output.milDimensions))")
                }
                guard !transposeRight else {
                    throw refusal(
                        "matmul \(node.output.name): attention's weighted values are attn · V, not "
                            + "attn · Vᵀ, so transposeRight must be false")
                }
                return MatmulPlan(form: .context, weight: [], transposeRight: false)

            default:
                throw refusal(
                    "matmul \(node.output.name): "
                        + "\(ANETensorLayout.milShape(input.milDimensions)) against a value is "
                        + "neither of attention's two contractions")
        }
    }

    mutating func emitAttention(
        _ node: GraphNode, _ result: String, _ output: ANETensorLayout,
        form: MatmulPlan.Form
    ) throws(EngineError) {
        // [0, 2]: the unit axes of [1, C, 1, S] are the outermost and second-innermost, so dropping them gives the [C, S] matmul takes.
        let axes = emitter.int32VectorConstant([0, 2], stem: "attention_axes")
        let transposeFalse = emitter.boolConstant(false, stem: "transpose_false")
        let transposeTrue = emitter.boolConstant(true, stem: "transpose_true")

        switch form {
            case .scores:
                let queries = try flatten(node.inputs[0], axes: axes)
                let keys = try flatten(node.inputs[1], axes: axes)
                emitter.operation(
                    "matmul", result: result, dimensions: output.milDimensions,
                    arguments: [
                        ("transpose_x", transposeTrue), ("transpose_y", transposeFalse),
                        ("x", queries), ("y", keys)
                    ])
            case .context:
                // Values first, weights second — the reverse of the node's operand order — because V · attnᵀ is what lands channel-major as [C, Sq] rather than [Sq, C].
                let values = try flatten(node.inputs[1], axes: axes)
                let weights = try operand(node.inputs[0])
                guard case .channelSequence(let channels, let sequence) = output else {
                    throw refusal("matmul \(node.output.name): the context must land on [1, C, 1, S]")
                }
                let contracted = emitter.symbols.temporary("\(node.output.name)_flat")
                emitter.operation(
                    "matmul", result: contracted, dimensions: [channels, sequence],
                    arguments: [
                        ("transpose_x", transposeFalse), ("transpose_y", transposeTrue),
                        ("x", values), ("y", weights)
                    ])
                emitter.operation(
                    "expand_dims", result: result, dimensions: output.milDimensions,
                    arguments: [("axes", axes), ("x", contracted)])
            case .convolution, .matrix:
                throw refusal("matmul \(node.output.name): not an attention contraction")
        }
    }

    private mutating func flatten(
        _ name: String, axes: String
    ) throws(EngineError) -> String {
        guard case .channelSequence(let channels, let sequence) = try layout(of: name) else {
            throw refusal("\(name): only a [1, C, 1, S] value can be flattened for a matmul")
        }
        let flattened = emitter.symbols.temporary("\(name)_flat")
        emitter.operation(
            "squeeze", result: flattened, dimensions: [channels, sequence],
            arguments: [("axes", axes), ("x", try operand(name))])
        return flattened
    }
}
