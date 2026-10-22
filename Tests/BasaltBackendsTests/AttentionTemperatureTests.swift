import BasaltCore
import Foundation
import Testing

@testable import BasaltBackends

/// YaRN asks for two things and only one of them is a frequency table.
///
/// The other is an attention temperature — the logits divided by `t`, with
/// `sqrt(1/t) = 0.1·ln(s) + 1` — and it is the term that made YaRN a refusal
/// rather than another entry in the frequency series. A runtime that applied
/// YaRN's frequencies and skipped its temperature would stretch the model's
/// sense of distance correctly and flatten every attention distribution it
/// produces. That reads as vagueness rather than as an error, and no shape
/// check, no finiteness check and no perplexity spot-check on a short prompt
/// would find it.
///
/// So this asks whether the block's softmax actually carries the multiplier.
/// Both tokens sit at position zero, where the rotation is the identity — which
/// takes the frequency table out of the comparison entirely and leaves the
/// temperature as the only thing that can differ between the two runs.
@Suite("Attention temperature")
struct AttentionTemperatureTests {
    private func dispatcher() -> BackendDispatcher {
        let (sut, _) = BackendDispatcher.discovering([ReferenceBackend.self])
        return sut
    }

    /// The weight the second row put on the first position, recovered from the
    /// block's own output.
    ///
    /// The block is wired so that its second row is `h + p·v₀ + (1 - p)·v₁`:
    /// one head, an identity output projection and no feed-forward. So `p` is
    /// readable, and `logit(p)` is the score difference the softmax was handed
    /// — which is what a multiplier on the logits multiplies.
    private func attentionOnFirstPosition(
        _ weights: ModelWeights, hidden: [Float], support: ArchitectureSupport
    ) throws -> Float {
        let store = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: weights.architecture, capacity: 2, storage: .none(.float32),
                budgetBytes: 1 << 20))
        let output = try TransformerLayer(
            layer: 0, of: weights, dispatcher: dispatcher(), support: support
        )
        .forward(
            hidden: try TensorFixtures.float32(hidden, shape: [8, 2]),
            positions: [0, 0], cache: store
        )
        .toFloat32Array()

        var values = MutableTensor(dataType: .float32, shape: try TensorShape([2, 8]))
        try store.read(.values, layer: 0, head: 0, into: &values)
        let plane = try values.toFloat32Array()
        var numerator: Float = 0
        var denominator: Float = 0
        for element in 0 ..< 8 {
            let first = plane[element * 2]
            let second = plane[element * 2 + 1]
            let contributed = output[8 + element] - hidden[8 + element]
            numerator += (contributed - second) * (first - second)
            denominator += (first - second) * (first - second)
        }
        return numerator / denominator
    }

    @Test func `yarn's temperature multiplies the scores the softmax is handed`() throws {
        var sut = HandBuiltModel(
            width: 8, heads: 1, keyValueHeads: 1, headDimension: 8, feedForward: 8)
        sut.addBlock(0, seed: 401)
        sut.set("blk.0.attn_output.weight", shape: [8, 8], values: HandBuiltModel.identity(8))
        sut.set("blk.0.ffn_down.weight", shape: [8, 8], values: [Float](repeating: 0, count: 64))
        let weights = try sut.build()

        let stretched = RotaryScaling.yarn(
            factor: 8, originalContextLength: 4096, betaFast: 32, betaSlow: 1,
            attentionFactor: nil)
        let plain = try ArchitectureSupport(of: weights, scaling: RotaryScaling.none)
        let yarn = try ArchitectureSupport(of: weights, scaling: stretched)
        #expect(plain.attentionScale == 1)
        #expect(yarn.attentionScale > 1.4, "the fixture's factor gives too small a temperature")

        let hidden = TensorFixtures.values(count: 16, seed: 41, scale: 0.5)
        let before = try attentionOnFirstPosition(weights, hidden: hidden, support: plain)
        let after = try attentionOnFirstPosition(weights, hidden: hidden, support: yarn)
        #expect(before > 0.001 && before < 0.999, "the softmax was already saturated")

        // A multiplier on the logits is a multiplier on the log-odds, exactly,
        // for a two-way softmax. So the temperature is readable as a ratio and
        // not merely as a difference.
        let plainLogit = Foundation.logf(before / (1 - before))
        let yarnLogit = Foundation.logf(after / (1 - after))
        #expect(abs(plainLogit) > 0.05, "the scores were too close to tell a ratio from noise")
        #expect(
            Tolerance.agree(yarnLogit / plainLogit, yarn.attentionScale, relative: 1e-3),
            "the scores scaled by \(yarnLogit / plainLogit), not by \(yarn.attentionScale)")
        // And the root would have been the plausible wrong answer.
        #expect(
            !Tolerance.agree(
                yarnLogit / plainLogit, yarn.attentionScale.squareRoot(), relative: 1e-2),
            "carrying sqrt(1/t) instead of 1/t would have matched too")
    }

    @Test func `a checkpoint that declares yarn is run rather than refused`() throws {
        // The refusal is gone, and what replaces it is the whole scheme: a
        // frequency series from the ramp and a temperature on the softmax, both
        // resolved once at load.
        var sut = HandBuiltModel(
            width: 8, heads: 2, keyValueHeads: 2, headDimension: 4, feedForward: 8,
            ropeTheta: 1_000_000, contextLength: 131_072)
        sut.addBlock(0, seed: 402)
        let weights = try sut.build(metadata: [
            ("rope_scaling.rope_type", .string("yarn")),
            ("rope_scaling.factor", .float(4)),
            ("rope_scaling.original_max_position_embeddings", .integer(32768))
        ])
        let support = try ArchitectureSupport(of: weights)
        let declared = RotaryScaling.yarn(
            factor: 4, originalContextLength: 32768, betaFast: 32, betaSlow: 1,
            attentionFactor: nil)
        #expect(support.scaling == declared)
        #expect(support.attentionScale > 1)
        // The series it produces is not the unscaled one and not the linear
        // one, which is the whole reason the scheme has a name.
        let unscaled = RotaryScaling.none.inverseFrequencies(headDimension: 4, theta: 1_000_000)
        let linear = RotaryScaling.linear(factor: 4)
            .inverseFrequencies(headDimension: 4, theta: 1_000_000)
        #expect(support.inverseFrequencies != unscaled)
        #expect(support.inverseFrequencies != linear)

        let store = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: weights.architecture, capacity: 2, budgetBytes: 1 << 20))
        let output = try TransformerLayer(layer: 0, of: weights, dispatcher: dispatcher())
            .forward(
                hidden: try TensorFixtures.float32(
                    TensorFixtures.values(count: 16, seed: 42, scale: 0.5), shape: [8, 2]),
                positions: [0, 1], cache: store
            )
            .toFloat32Array()
        #expect(output.allSatisfy { $0.isFinite })
    }
}
