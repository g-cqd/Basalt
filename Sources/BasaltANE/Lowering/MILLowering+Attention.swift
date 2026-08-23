import BasaltCore

/// Attention's own two contractions — the only matmuls in a transformer block
/// whose right operand is a value rather than a weight.
///
/// **Why they need their own spelling.** Every other matmul here contracts an
/// activation against a resident constant, and the constant can be declared in
/// whatever shape the op wants. These two contract two activations, both of
/// which arrive in the `[1, C, 1, S]` layout the projections produce, and
/// `matmul` refuses a rank-4 operand. So each one drops the two unit axes with a
/// `squeeze`, does the contraction as a rank-2 `matmul`, and — for the second —
/// puts the axes back with an `expand_dims`.
///
/// All three ops were verified accepted on build 26A5388g, including `matmul`
/// with two liveins, which nothing else in this backend needed. The scores
/// contraction was checked exactly against a hand-summed reference.
///
/// **What is still missing, and it is not rope.** Multi-head attention contracts
/// *per head*, and this contracts over the whole channel axis — so a region with
/// more than one head in the core would mix them. Per-head slicing is expressible
/// in MIL (`slice_by_index` is accepted, and `concat` with `interleave=`), but
/// ``GraphOperation`` has no node for a slice, so it cannot be asked for. Causal
/// masking is in the same position: `band_part` is rejected and no node names a
/// mask. Neither limits a single-token decode step, which needs no mask and
/// whose scores are one row.
extension MILLowering {
    /// Classifies one of the two contractions, or refuses it with the geometry
    /// that does not line up.
    ///
    /// - Complexity: O(1).
    func attentionPlan(
        _ node: GraphNode, input: ANETensorLayout, output: ANETensorLayout,
        right: ANETensorLayout?
    ) throws(EngineError) -> MatmulPlan {
        let transposeRight = node.attributes.transposeRight ?? true
        switch (input, output, right) {
        // scores = q · kᵀ. In the engine's convention both operands are S rows
        // of C and the contraction is over C, which is `A · Bᵀ` — so
        // `transposeRight` is true, as it is for a projection. In *this* layout
        // both are stored channel-major, so the same arithmetic is spelled
        // `transpose_x`, which is the inversion this comment exists for.
        case (.channelSequence(let queryChannels, let queries),
              .matrix(let outputRows, let outputColumns),
              .channelSequence(let keyChannels, let keys)?):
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

        // context = attn · V. Here `transposeRight` is false, because attn is
        // Sq rows of Sk and V is Sk rows of C: the contraction is over the
        // *inner* index of both, not a shared trailing one.
        case (.matrix(let rows, let inner),
              .channelSequence(let outputChannels, let outputSequence),
              .channelSequence(let valueChannels, let values)?):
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

    /// Emits a contraction between two values.
    ///
    /// - Complexity: two or three statements.
    mutating func emitAttention(
        _ node: GraphNode, _ result: String, _ output: ANETensorLayout,
        form: MatmulPlan.Form
    ) throws(EngineError) {
        // `[0, 2]` for both directions: the unit axes of [1, C, 1, S] are the
        // outermost and the second-innermost, and dropping them gives the [C, S]
        // that `matmul` will take.
        let axes = emitter.int32VectorConstant([0, 2], stem: "attention_axes")
        // Literals deduplicate by value, so these two are whichever identifiers
        // the first `false` and the first `true` in the region were given — the
        // same way a convolution's unit strides and unit dilations share one
        // declaration. The stems name what they are, not where they are used.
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
                    ("x", queries), ("y", keys),
                ])
        case .context:
            // The values come first and the weights second, which is the other
            // way round from the node: the result has to land channel-major, and
            // `V · attnᵀ` is the orientation that produces [C, Sq] rather than
            // [Sq, C].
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
                    ("x", values), ("y", weights),
                ])
            emitter.operation(
                "expand_dims", result: result, dimensions: output.milDimensions,
                arguments: [("axes", axes), ("x", contracted)])
        case .convolution, .matrix:
            throw refusal("matmul \(node.output.name): not an attention contraction")
        }
    }

    /// Drops the two unit axes of a `[1, C, 1, S]` value, giving `[C, S]`.
    ///
    /// One squeeze per value per use. A block squeezes `q`, `k` and `v` once
    /// each, so deduplicating would save nothing worth the bookkeeping.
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
