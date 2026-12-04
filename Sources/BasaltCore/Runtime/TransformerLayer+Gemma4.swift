/// Gemma 4 per-head gain-free V RMSNorm and per-layer embedding (PLE) gate/projection helpers for ``TransformerLayer``.
extension TransformerLayer {
    /// Gain-free RMSNorm over each head (`[headDimension, heads · tokens]`) for Gemma 4 value vectors.
    func normalisePerHeadGainFree(
        _ input: consuming MutableTensor, heads: Int, headDimension: Int,
        tokens: Int, scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        let shape = input.shape
        let perHead = try TensorShape([headDimension, heads * tokens])
        let reinterpreted = try MutableTensor(
            dataType: input.dataType, shape: perHead, bytes: input.bytes)
        let request = try NormalisationRequest(
            input: try reinterpreted.view(named: "v_norm"), gain: nil,
            epsilon: architecture.normEpsilon)
        var output =
            scratch?.take(dataType: .float32, shape: perHead)
            ?? MutableTensor(dataType: .float32, shape: perHead)
        try dispatcher.backend(for: request.descriptor).rmsNorm(request, into: &output)
        scratch?.give(input)
        return try MutableTensor(dataType: .float32, shape: shape, bytes: output.bytes)
    }

    /// Per-layer embedding block residual: `x + post_norm(proj(gelu_tanh(inp_gate(x)) * perLayerInput))`.
    func applyPerLayerEmbedding(
        _ input: consuming MutableTensor, perLayerInput: TensorView,
        gateName: String, projName: String, postNormName: String?, scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        let gated = try project(try input.view(), by: gateName, scratch: scratch)
        let actReq = try ActivationRequest(
            input: perLayerInput, gate: try gated.view(), kind: architecture.activation)
        var activated =
            scratch?.take(dataType: .float32, shape: gated.shape)
            ?? MutableTensor(dataType: .float32, shape: gated.shape)
        try dispatcher.backend(for: actReq.descriptor).activation(actReq, into: &activated)
        scratch?.give(gated)
        var projected = try project(try activated.view(), by: projName, scratch: scratch)
        scratch?.give(activated)
        if let postNormName {
            let normed = try normalise(try projected.view(), gain: postNormName, scratch: scratch)
            scratch?.give(projected)
            projected = normed
        }
        let result = try add(try input.view(), projected)
        scratch?.give(input)
        return result
    }
}
