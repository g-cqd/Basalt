import Synchronization

/// Hook allowing an external accelerator backend (such as `BasaltANE`'s `ANEFeedForwardStage` over
/// `ANESharedEventPair` hardware events, or `MultiplexedComputeBackend`) to take ownership of specific
/// transformer layers' feed-forward sub-blocks during live multi-layer LLM prefill while Metal drives
/// stateful KV-cache attention.
public protocol PrefillFeedForwardOffload: Sendable {
    /// Fixed prompt-chunk width this offload was compiled for.
    var tokenCount: Int { get }
    /// Executes the feed-forward sub-block (including pre-FFN norm and residual add) for `layer`,
    /// returning `nil` if `layer` is not offloaded (caller runs the normal Metal/CPU path).
    func executeFeedForward(
        layer: Int, afterAttention: TensorView
    ) throws(EngineError) -> MutableTensor?
}

/// Live multi-layer heterogeneous prefill pipeline (**Metal GPU attention + ANE/Multiplexed FFN**).
///
/// Splits a `LanguageModel`'s prefill across hardware accelerators:
/// - **Attention + KV cache append:** executes on the primary `dispatcher` (Metal GPU / compiled graph).
/// - **Feed-forward sub-blocks (`blk.N.ffn_*`):** dispatched to `offload` when installed (e.g., fused
///   FP16/INT8 MIL regions on the Apple Neural Engine synchronized through hardware `ANESharedEventPair`
///   `IOSurfaceSharedEvent ↔ MTLSharedEvent`, or `MultiplexedComputeBackend` column-split GPU+CPU+ANE).
/// - **Output norm & head projection:** executes on the primary `dispatcher`, producing next-token logits
///   directly comparable to the single-device Metal/Reference oracle.
extension LanguageModel {
    /// Runs a multi-layer prefill chunk using `offload` for offloaded feed-forward sub-blocks and
    /// `dispatcher` (Metal/AMX/Reference) for attention, KV caching, and any non-offloaded layers.
    public func heterogeneousPrefillNormalisedStates(
        tokens: [Int],
        positions: [Int],
        cache: any DecoderCache,
        offload: any PrefillFeedForwardOffload,
        scratch: ScratchArena? = nil
    ) throws(EngineError) -> MutableTensor {
        guard tokens.count == positions.count, !tokens.isEmpty else {
            throw EngineError.shapeMismatch(expected: [positions.count], actual: [tokens.count])
        }
        guard tokens.count == offload.tokenCount else {
            throw EngineError.shapeMismatch(expected: [offload.tokenCount], actual: [tokens.count])
        }
        try cacheRequirements.validate(cache, tokenCount: tokens.count)
        let recurrent = try cacheRequirements.hostRecurrentState(in: cache)
        var hidden = try embed(tokens, scratch: scratch)
        do throws(EngineError) {
            for layer in layers {
                let next = try layer.forwardWithOffload(
                    hidden: try hidden.view(named: "hidden"),
                    positions: positions,
                    cache: cache,
                    offload: offload,
                    scratch: scratch)
                scratch?.give(hidden)
                hidden = next
            }
            recurrent?.advance(by: tokens.count)
            let normalised = try normalise(try hidden.view(named: "hidden"), scratch: scratch)
            scratch?.give(hidden)
            return normalised
        } catch {
            scratch?.give(hidden)
            throw error
        }
    }

    /// Convenience entry point returning last-position logits from a heterogeneous prefill pass.
    public func heterogeneousPrefillLogitsOfLastPosition(
        tokens: [Int],
        positions: [Int],
        cache: any DecoderCache,
        offload: any PrefillFeedForwardOffload,
        scratch: ScratchArena? = nil
    ) throws(EngineError) -> [Float] {
        let normalised = try heterogeneousPrefillNormalisedStates(
            tokens: tokens, positions: positions, cache: cache, offload: offload, scratch: scratch)
        let rowCount = normalised.shape.dimensions.count >= 2 ? normalised.shape.dimensions[1] : 1
        let last = try normalised.view(named: "normalised").rows((rowCount - 1) ..< rowCount)
        let logits = try projectAfterForward(last, cache: cache, scratch: scratch)
        return try logits.toFloat32Array()
    }
}

extension TransformerLayer {
    func forwardWithOffload(
        hidden: TensorView,
        positions: [Int],
        cache: any DecoderCache,
        offload: any PrefillFeedForwardOffload,
        scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        try requireCompatible(cache)
        let attention: (output: MutableTensor, normalised: MutableTensor?)
        if linearAttention != nil {
            attention = try linearAttentionHalf(hidden: hidden, cache: cache, scratch: scratch)
        } else {
            attention = try attentionHalf(
                hidden: hidden, positions: positions, cache: cache, scratch: scratch,
                isBidirectional: false)
        }
        var output: MutableTensor
        if let offloaded = try offload.executeFeedForward(
            layer: index, afterAttention: try attention.output.view(named: "after_attn"))
        {
            scratch?.give(attention.output)
            output = offloaded
        } else {
            output = try feedForwardHalf(afterAttention: attention.output, scratch: scratch)
        }
        if let scalar = layerOutputScalar {
            output.withMutableSpan(of: Float.self) { dst in
                for i in 0 ..< dst.count { dst[i] *= scalar }
            }
        }
        if let normalised = attention.normalised { scratch?.give(normalised) }
        return output
    }
}
