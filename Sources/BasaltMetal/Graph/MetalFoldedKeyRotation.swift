import BasaltCore

/// What the cache append reads for its keys: the attention node's own key operand, or, when a `rope` node was
/// folded into the append, that node's unrotated input together with its tables.
struct MetalFoldedKeyRotation {
    /// The value the append addresses. A folded rotation leaves the node's key operand unwritten.
    let keySource: String
    let tables: (cosine: String, sine: String)?
    let interleaved: Bool

    /// `rotation` is the `rope` node the plan folded into this attention's append, if any.
    init(attention node: GraphNode, rotation: GraphNode?) throws(EngineError) {
        guard let rotation else {
            keySource = node.inputs[1]
            tables = nil
            interleaved = false
            return
        }
        guard rotation.operation == .rope, rotation.inputs.count == 3,
            rotation.output.name == node.inputs[1]
        else {
            throw MetalGraphBuilder.refusal(
                "attention \(node.output.name) was planned with a folded key rotation that "
                    + "does not produce its keys. MetalGraphFusion.rotatedAppendFold requires "
                    + "both, so reaching this means the plan and the emitter disagree")
        }
        guard let pairing = rotation.attributes.pairing else {
            throw MetalGraphBuilder.refusal(
                "rope \(rotation.output.name) has no pairing. Interleaved (i, i+1) and halved "
                    + "(i, i + headDim/2) are both in the wild at identical shapes, and "
                    + "choosing wrongly gives fluent output that ignores word order")
        }
        keySource = rotation.inputs[0]
        tables = (cosine: rotation.inputs[1], sine: rotation.inputs[2])
        interleaved = pairing == .interleaved
    }
}
