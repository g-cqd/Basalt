/// A compiled region whose logit output can be reduced to greedy token identifiers directly on the device,
/// avoiding multi-megabyte logit readback and host scans for speculative draft and verification passes.
public protocol GreedyLogitGraph: CompiledGraph {
    /// Executes the region and reduces `rows` consecutive rows of width `vocabulary` in `logitsOutput` to
    /// their greedy argmax token identifiers on the device, copying back only `extraOutputs` (e.g. hidden states)
    /// and the `rows` chosen identifiers.
    func executeArgmax(
        inputs: [String: TensorView],
        logitsOutput: String,
        rows: Int,
        vocabulary: Int,
        extraOutputs: inout [String: MutableTensor],
        cache: (any KeyValueCache)?
    ) throws(EngineError) -> [Int]
}
