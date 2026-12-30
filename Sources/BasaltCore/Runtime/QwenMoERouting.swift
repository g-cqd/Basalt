import Foundation

/// The routed-expert router of Qwen3.5 mixture-of-experts text models (`qwen3_5_moe_text`): from one token's expert
/// logits to the experts that run and the weight each one contributes.
///
/// Provenance: `Qwen3_5MoeTopKRouter` and `Qwen3_5MoeSparseMoeBlock` in huggingface/transformers at commit
/// a672eb5f474b8b30173e9f96eab66adf292da635. Their order is:
/// 1. softmax of the logits over **all** experts, computed in single precision;
/// 2. the `topK` largest probabilities (`torch.topk`, sorted, largest first);
/// 3. those probabilities divided by their own sum, unconditionally. Qwen3.5 has no `norm_topk_prob` switch; Qwen3-MoE
///    (default `false`) and Qwen3-Next (default `true`) do, and are different configurations of different models.
///
/// This is a mathematical component only. It does not apply the experts, the always-on shared expert, or the shared
/// expert's sigmoid gate (`sigmoid(shared_expert_gate(x)) * shared_expert(x)`), and it is not checkpoint support. llama.cpp's
/// `build_moe_ffn` computes the same selection for this model (softmax gating, normalised weights); it additionally clamps
/// the weight sum at 6.1035e-5 (2^-14) and multiplies by `expert_weights_scale`. The clamp cannot act below 16384 experts:
/// the sum of the selected probabilities is at least the largest probability, which is at least `1 / experts`. The scale is not
/// part of the upstream router, so it is not applied here.
///
/// Arithmetic: every step runs in binary32, in the order torch's CPU kernel performs it for a float32 row
/// (pytorch v2.14.1, `aten/src/ATen/native/cpu/SoftMaxKernel.cpp`, `_vec_softmax_lastdim`): the row maximum; `exp(x - max)`;
/// the sum of those; **one reciprocal** of the sum; each probability as `exp * reciprocal`. The selected probabilities are then
/// summed and each is divided by that sum (`router_top_value /= router_top_value.sum(...)`, a true division). Two things stay
/// different from torch and cannot be made equal by reading the source: its `exp` is a vectorised Sleef routine (this one is
/// the platform's `expf`), and its reductions add in vector lanes (this one adds in index order, then in ranking order). Both
/// are a few binary32 steps; the oracle tests bound them rather than hide them.
///
/// Upstream runs in the model's dtype and casts the weights back to it (bfloat16 for released checkpoints); that cast belongs
/// to the checkpoint's precision, not to the routing, so the weights here keep binary32.
public enum QwenMoERouting {
    /// Routes one token.
    ///
    /// Equal probabilities are ordered by expert index, lower first, including at the boundary of the selection. Upstream
    /// leaves the order of ties unspecified (`torch.topk`, ggml's `argsort`), so this order is this implementation's
    /// contract, and nothing claims that other runtimes agree on tied rows. `-infinity` logits are legal: they are
    /// masked experts with probability zero, selected only after every expert with a positive probability.
    ///
    /// - Parameters:
    ///   - logits: One token's expert logits; at least one must be finite and the others finite or `-infinity`.
    ///   - topK: How many experts to select, from one to `logits.count`.
    /// - Returns: The selected experts, largest probability first, and their weights, which sum to one up to binary32 rounding.
    /// - Throws: `EngineError.invalidShape` for an empty row or a `topK` outside `1 ... logits.count`;
    ///   `EngineError.malformedField` for a NaN or `+infinity` logit (naming its position) or a row with no finite logit.
    ///   Nothing is returned and nothing is retained on a refusal.
    /// - Complexity: O(*experts* · *topK*) time worst case, O(*experts*) space.
    public static func route(logits: Span<Float>, topK: Int) throws(EngineError) -> MoERoutingSelection {
        let count = logits.count
        guard count > 0, topK >= 1, topK <= count else {
            throw EngineError.invalidShape(dimensions: [count, topK])
        }
        var maximum = -Float.infinity
        for index in 0 ..< count {
            let logit = logits[index]
            // NaN and +infinity make the softmax undefined (infinity minus infinity); upstream propagates NaN, which
            // would select experts by an arbitrary comparison, so the row is refused instead.
            guard logit.isFinite || logit == -.infinity else {
                throw EngineError.malformedField(
                    "MoE router logit \(index) is \(logit); it must be finite or -infinity")
            }
            maximum = Swift.max(maximum, logit)
        }
        guard maximum.isFinite else {
            throw EngineError.malformedField("MoE router row has no finite logit, so it has no probabilities")
        }

        if AlBasaltBridge.isAvailable, count <= 1_024, topK <= 64 {
            let row = (0 ..< count).map { logits[$0] }
            if let routed = AlBasaltBridge.moeRouteTopK(row, topK: topK),
                routed.experts.count == topK, routed.weights.count == topK
            {
                return MoERoutingSelection(
                    experts: routed.experts.map(Int.init), weights: routed.weights)
            }
        }

        // Binary32 throughout, in upstream's order. `logit - maximum` is at most zero, so `exp` cannot overflow, and the maximum
        // itself contributes exactly 1, so the sum is at least 1 and its reciprocal is a normal number.
        var exponentials = [Float](repeating: 0, count: count)
        var total: Float = 0
        for index in 0 ..< count {
            let value = exp(logits[index] - maximum)
            exponentials[index] = value
            total += value
        }
        let reciprocal = 1 / total

        var experts: [Int] = []
        var probabilities: [Float] = []
        experts.reserveCapacity(topK + 1)
        probabilities.reserveCapacity(topK + 1)
        for index in 0 ..< count {
            let probability = exponentials[index] * reciprocal
            if experts.count == topK, probability <= probabilities[topK - 1] { continue }
            // Strictly smaller entries are passed, so an equal earlier probability stays ahead of a later one.
            var position = experts.count
            while position > 0, probabilities[position - 1] < probability { position -= 1 }
            experts.insert(index, at: position)
            probabilities.insert(probability, at: position)
            if experts.count > topK {
                experts.removeLast()
                probabilities.removeLast()
            }
        }

        // The largest probability is at least about 1 / count, a normal number, so this sum is positive.
        var selectedTotal: Float = 0
        for probability in probabilities { selectedTotal += probability }
        let weights = probabilities.map { $0 / selectedTotal }
        return MoERoutingSelection(experts: experts, weights: weights)
    }
}
