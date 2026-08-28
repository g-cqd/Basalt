/// A compiled decode region that runs several steps per submission, each step's token chosen and fed to the next on the device. Caller must guarantee: a greedy policy, neutral penalties, an invariant constraint, and a checkpoint that doesn't softcap — none of which the chain can check itself.
public protocol ChainedDecodeGraph: CompiledGraph {
    /// May be run for fewer steps than this, but never more — the encoding, constants and staging buffers are sized to exactly this count.
    var chainedSteps: Int { get }

    /// `steps: 1` means "prepare nothing" — literally the unchained path, not a trivial chain of one. Returns `nil` on success, a reason string on failure.
    func prepareChain(
        steps: Int, residualInput: String, embedding: TensorView, embeddingScale: Float
    ) -> String?

    /// Refused rather than truncated when exceeded — a terminator silently dropped from the forbidden set would let a run continue past where it should stop.
    var chainedForbiddenCapacity: Int { get }

    /// `inputs` carries only the first step's residual stream; every other input is staged at `steps` × its single-step width, laid out in use order. Returns each step's chosen identifier oldest-first; step k+1's residual is the row named by entry k.
    func executeChain(
        inputs: [String: TensorView], steps: Int, forbidding forbidden: [Int],
        cache: (any KeyValueCache)?
    ) throws(EngineError) -> [Int]
}
