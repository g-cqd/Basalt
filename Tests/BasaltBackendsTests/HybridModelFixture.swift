import BasaltCore
import Foundation

/// Qwen3.5 in miniature: three gated delta-net blocks and one gated, partially rotated attention block,
/// every weight chosen by the test.
///
/// The numbers are small on purpose. The point is a model whose whole forward pass an independent
/// evaluation can recompute in double precision, so that a disagreement is a statement about the engine
/// and not about the fixture.
struct HybridModelFixture {
    static let width = 16
    static let heads = 2
    static let keyValueHeads = 1
    static let headDimension = 8
    static let ropeDimension = 4
    static let feedForward = 24
    static let vocabulary = 32
    static let keyHeads = 2
    static let valueHeads = 4
    static let keyDimension = 4
    static let valueDimension = 4
    static let convolutionWidth = 4
    static let epsilon: Float = 1e-6
    static let theta: Float = 10_000
    static let isLinear = [true, true, true, false]

    let order: ValueHeadOrder
    let seed: UInt64
    var model: HandBuiltModel

    var geometry: LinearAttentionGeometry {
        get throws(EngineError) {
            try LinearAttentionGeometry(
                convolutionWidth: Self.convolutionWidth, keyHeadCount: Self.keyHeads,
                valueHeadCount: Self.valueHeads, keyHeadDimension: Self.keyDimension,
                valueHeadDimension: Self.valueDimension, valueHeadOrder: order)
        }
    }

    init(order: ValueHeadOrder, seed: UInt64 = 7) throws(EngineError) {
        self.order = order
        self.seed = seed
        let geometry = try LinearAttentionGeometry(
            convolutionWidth: Self.convolutionWidth, keyHeadCount: Self.keyHeads,
            valueHeadCount: Self.valueHeads, keyHeadDimension: Self.keyDimension,
            valueHeadDimension: Self.valueDimension, valueHeadOrder: order)
        var model = HandBuiltModel(
            width: Self.width, heads: Self.heads, keyValueHeads: Self.keyValueHeads,
            headDimension: Self.headDimension, feedForward: Self.feedForward,
            layers: Self.isLinear.count, ropeTheta: Self.theta, normEpsilon: Self.epsilon,
            pairing: .halved, architecture: "qwen35", vocabularySize: Self.vocabulary,
            ropeDimension: Self.ropeDimension, attentionOutputGate: true,
            hybrid: HybridLayout(linearAttention: geometry, isLinear: Self.isLinear))
        for index in Self.isLinear.indices {
            if Self.isLinear[index] {
                Self.addLinearBlock(index, to: &model, geometry: geometry, seed: seed)
            } else {
                Self.addAttentionBlock(index, to: &model, seed: seed)
            }
        }
        model.set(
            "token_embd.weight", shape: [Self.width, Self.vocabulary],
            values: TensorFixtures.values(
                count: Self.width * Self.vocabulary, seed: seed &+ 900, scale: 0.8))
        model.set(
            "output_norm.weight", shape: [Self.width],
            values: TensorFixtures.values(count: Self.width, seed: seed &+ 901, scale: 0.3)
                .map { 1 + $0 })
        model.set(
            "output.weight", shape: [Self.width, Self.vocabulary],
            values: TensorFixtures.values(
                count: Self.width * Self.vocabulary, seed: seed &+ 902, scale: 0.6))
        self.model = model
    }

    private static func random(_ count: Int, _ seed: UInt64, scale: Float) -> [Float] {
        TensorFixtures.values(count: count, seed: seed, scale: scale)
    }

    private static func gains(_ count: Int, _ seed: UInt64) -> [Float] {
        random(count, seed, scale: 0.3).map { 1 + $0 }
    }

    /// The feed-forward every Qwen3.5 block shares, and the gain before it, which the GGUF names
    /// `post_attention_norm`.
    private static func addFeedForward(_ index: Int, to model: inout HandBuiltModel, seed: UInt64) {
        let base = seed &+ UInt64(index) &* 100
        model.set(
            "blk.\(index).post_attention_norm.weight", shape: [width], values: gains(width, base &+ 20))
        model.set(
            "blk.\(index).ffn_gate.weight", shape: [width, feedForward],
            values: random(width * feedForward, base &+ 21, scale: 0.5))
        model.set(
            "blk.\(index).ffn_up.weight", shape: [width, feedForward],
            values: random(width * feedForward, base &+ 22, scale: 0.5))
        model.set(
            "blk.\(index).ffn_down.weight", shape: [feedForward, width],
            values: random(feedForward * width, base &+ 23, scale: 0.5))
    }

    static func addLinearBlock(
        _ index: Int, to model: inout HandBuiltModel, geometry: LinearAttentionGeometry,
        seed: UInt64
    ) {
        let base = seed &+ UInt64(index) &* 100
        let channels = geometry.convolutionChannels
        model.set("blk.\(index).attn_norm.weight", shape: [width], values: gains(width, base &+ 1))
        model.set(
            "blk.\(index).attn_qkv.weight", shape: [width, channels],
            values: random(width * channels, base &+ 2, scale: 0.6))
        model.set(
            "blk.\(index).attn_gate.weight", shape: [width, geometry.valueWidth],
            values: random(width * geometry.valueWidth, base &+ 3, scale: 0.6))
        model.set(
            "blk.\(index).ssm_conv1d.weight", shape: [convolutionWidth, channels],
            values: random(convolutionWidth * channels, base &+ 4, scale: 0.8))
        model.set(
            "blk.\(index).ssm_dt.bias", shape: [valueHeads],
            values: random(valueHeads, base &+ 5, scale: 0.5))
        // Stored already negated, the way the converter writes `-exp(A_log)`.
        model.set(
            "blk.\(index).ssm_a", shape: [valueHeads],
            values: random(valueHeads, base &+ 6, scale: 0.9).map { -(1.1 + $0) })
        model.set(
            "blk.\(index).ssm_beta.weight", shape: [width, valueHeads],
            values: random(width * valueHeads, base &+ 7, scale: 0.8))
        model.set(
            "blk.\(index).ssm_alpha.weight", shape: [width, valueHeads],
            values: random(width * valueHeads, base &+ 8, scale: 0.8))
        model.set(
            "blk.\(index).ssm_norm.weight", shape: [valueDimension], values: gains(valueDimension, base &+ 9))
        model.set(
            "blk.\(index).ssm_out.weight", shape: [geometry.valueWidth, width],
            values: random(geometry.valueWidth * width, base &+ 10, scale: 0.6))
        addFeedForward(index, to: &model, seed: seed)
    }

    static func addAttentionBlock(_ index: Int, to model: inout HandBuiltModel, seed: UInt64) {
        let base = seed &+ UInt64(index) &* 100
        model.set("blk.\(index).attn_norm.weight", shape: [width], values: gains(width, base &+ 1))
        // Twice as wide: each head's `headDimension` query values, then its `headDimension` gate values.
        model.set(
            "blk.\(index).attn_q.weight", shape: [width, 2 * heads * headDimension],
            values: random(width * 2 * heads * headDimension, base &+ 2, scale: 0.6))
        model.set(
            "blk.\(index).attn_k.weight", shape: [width, keyValueHeads * headDimension],
            values: random(width * keyValueHeads * headDimension, base &+ 3, scale: 0.6))
        model.set(
            "blk.\(index).attn_v.weight", shape: [width, keyValueHeads * headDimension],
            values: random(width * keyValueHeads * headDimension, base &+ 4, scale: 0.6))
        model.set(
            "blk.\(index).attn_output.weight", shape: [heads * headDimension, width],
            values: random(heads * headDimension * width, base &+ 5, scale: 0.6))
        model.set(
            "blk.\(index).attn_q_norm.weight", shape: [headDimension],
            values: gains(headDimension, base &+ 6))
        model.set(
            "blk.\(index).attn_k_norm.weight", shape: [headDimension],
            values: gains(headDimension, base &+ 7))
        addFeedForward(index, to: &model, seed: seed)
    }

    func tensor(_ name: String) -> [Double] {
        (model.tensors.first { $0.name == name }?.values ?? []).map(Double.init)
    }
}
