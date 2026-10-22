import BasaltCore
import Foundation

/// Qwen3.5 in miniature on this suite's own fixture: gated delta-net blocks and gated, partially rotated attention
/// blocks, every weight chosen by the test. A second copy of the geometry in `BasaltBackendsTests`'
/// `HybridModelFixture`, deliberately: that file judges the host path against an independent evaluation, this one
/// judges the compiled path against the host path, and the two suites must not be able to drift into agreeing
/// because they share a fixture.
extension GraphFixtures {
    struct HybridShape: Sendable {
        var width = 16
        var heads = 2
        var keyValueHeads = 1
        var headDimension = 8
        var ropeDimension = 4
        var feedForward = 24
        var vocabulary = 32
        var keyHeads = 2
        var valueHeads = 4
        var keyDimension = 4
        var valueDimension = 4
        var convolutionWidth = 4
        var isLinear = [true, true, true, false]
        var order = ValueHeadOrder.tiled

        /// A key head as wide as a real checkpoint's, so the delta-rule kernel runs at its working geometry.
        static func wide(order: ValueHeadOrder) -> HybridShape {
            HybridShape(
                width: 64, heads: 4, keyValueHeads: 2, headDimension: 32, ropeDimension: 16,
                feedForward: 48, vocabulary: 48, keyHeads: 2, valueHeads: 4, keyDimension: 128,
                valueDimension: 128, convolutionWidth: 4, isLinear: [true, false, true, true, false],
                order: order)
        }

        var geometry: LinearAttentionGeometry {
            get throws(EngineError) {
                try LinearAttentionGeometry(
                    convolutionWidth: convolutionWidth, keyHeadCount: keyHeads,
                    valueHeadCount: valueHeads, keyHeadDimension: keyDimension,
                    valueHeadDimension: valueDimension, valueHeadOrder: order)
            }
        }
    }

    static func hybrid(_ shape: HybridShape, seed: UInt64 = 7) throws -> GraphFixtures {
        let geometry = try shape.geometry
        var fixture = GraphFixtures(
            architecture: ArchitectureMetadata(
                architecture: "qwen35", layerCount: shape.isLinear.count,
                embeddingDimension: shape.width, feedForwardDimension: shape.feedForward,
                headCount: shape.heads, keyValueHeadCount: shape.keyValueHeads,
                headDimension: shape.headDimension, vocabularySize: shape.vocabulary,
                contextLength: 4096, normEpsilon: 1e-6, ropeTheta: 10_000, ropePairing: .halved,
                activation: .silu, tiesWordEmbeddings: false, ropeDimension: shape.ropeDimension,
                attentionOutputGate: true,
                hybrid: HybridLayout(linearAttention: geometry, isLinear: shape.isLinear)))
        func random(_ count: Int, _ offset: UInt64, _ scale: Float) -> [Float] {
            values(count: count, seed: seed &+ offset, scale: scale)
        }
        func gains(_ count: Int, _ offset: UInt64) -> [Float] {
            random(count, offset, 0.3).map { 1 + $0 }
        }
        let width = shape.width
        fixture.set(
            "token_embd.weight", shape: [width, shape.vocabulary],
            values: random(width * shape.vocabulary, 900, 0.8))
        fixture.set("output_norm.weight", shape: [width], values: gains(width, 901))
        fixture.set(
            "output.weight", shape: [width, shape.vocabulary],
            values: random(width * shape.vocabulary, 902, 0.6))
        for (index, linear) in shape.isLinear.enumerated() {
            let base = UInt64(index) &* 100
            fixture.set(
                "blk.\(index).post_attention_norm.weight", shape: [width],
                values: gains(width, base &+ 20))
            fixture.set(
                "blk.\(index).ffn_gate.weight", shape: [width, shape.feedForward],
                values: random(width * shape.feedForward, base &+ 21, 0.5))
            fixture.set(
                "blk.\(index).ffn_up.weight", shape: [width, shape.feedForward],
                values: random(width * shape.feedForward, base &+ 22, 0.5))
            fixture.set(
                "blk.\(index).ffn_down.weight", shape: [shape.feedForward, width],
                values: random(shape.feedForward * width, base &+ 23, 0.5))
            fixture.set(
                "blk.\(index).attn_norm.weight", shape: [width], values: gains(width, base &+ 1))
            if linear {
                fixture.addLinearBlock(index, shape: shape, geometry: geometry, seed: seed)
            } else {
                fixture.addGatedAttentionBlock(index, shape: shape, seed: seed)
            }
        }
        return fixture
    }

    private mutating func addLinearBlock(
        _ index: Int, shape: HybridShape, geometry: LinearAttentionGeometry, seed: UInt64
    ) {
        let base = UInt64(index) &* 100
        let channels = geometry.convolutionChannels
        func random(_ count: Int, _ offset: UInt64, _ scale: Float) -> [Float] {
            Self.values(count: count, seed: seed &+ base &+ offset, scale: scale)
        }
        set(
            "blk.\(index).attn_qkv.weight", shape: [shape.width, channels],
            values: random(shape.width * channels, 2, 0.6))
        set(
            "blk.\(index).attn_gate.weight", shape: [shape.width, geometry.valueWidth],
            values: random(shape.width * geometry.valueWidth, 3, 0.6))
        set(
            "blk.\(index).ssm_conv1d.weight", shape: [shape.convolutionWidth, channels],
            values: random(shape.convolutionWidth * channels, 4, 0.8))
        set(
            "blk.\(index).ssm_dt.bias", shape: [shape.valueHeads],
            values: random(shape.valueHeads, 5, 0.5))
        // Stored already negated, the way the converter writes `-exp(A_log)`.
        set(
            "blk.\(index).ssm_a", shape: [shape.valueHeads],
            values: random(shape.valueHeads, 6, 0.9).map { -(1.1 + $0) })
        set(
            "blk.\(index).ssm_beta.weight", shape: [shape.width, shape.valueHeads],
            values: random(shape.width * shape.valueHeads, 7, 0.8))
        set(
            "blk.\(index).ssm_alpha.weight", shape: [shape.width, shape.valueHeads],
            values: random(shape.width * shape.valueHeads, 8, 0.8))
        set(
            "blk.\(index).ssm_norm.weight", shape: [shape.valueDimension],
            values: random(shape.valueDimension, 9, 0.3).map { 1 + $0 })
        set(
            "blk.\(index).ssm_out.weight", shape: [geometry.valueWidth, shape.width],
            values: random(geometry.valueWidth * shape.width, 10, 0.6))
    }

    private mutating func addGatedAttentionBlock(_ index: Int, shape: HybridShape, seed: UInt64) {
        let base = UInt64(index) &* 100
        func random(_ count: Int, _ offset: UInt64, _ scale: Float) -> [Float] {
            Self.values(count: count, seed: seed &+ base &+ offset, scale: scale)
        }
        let queryWidth = shape.heads * shape.headDimension
        let keyWidth = shape.keyValueHeads * shape.headDimension
        // Twice as wide: each head's query values, then its gate values.
        set(
            "blk.\(index).attn_q.weight", shape: [shape.width, 2 * queryWidth],
            values: random(shape.width * 2 * queryWidth, 2, 0.6))
        set(
            "blk.\(index).attn_k.weight", shape: [shape.width, keyWidth],
            values: random(shape.width * keyWidth, 3, 0.6))
        set(
            "blk.\(index).attn_v.weight", shape: [shape.width, keyWidth],
            values: random(shape.width * keyWidth, 4, 0.6))
        set(
            "blk.\(index).attn_output.weight", shape: [queryWidth, shape.width],
            values: random(queryWidth * shape.width, 5, 0.6))
        set(
            "blk.\(index).attn_q_norm.weight", shape: [shape.headDimension],
            values: random(shape.headDimension, 6, 0.3).map { 1 + $0 })
        set(
            "blk.\(index).attn_k_norm.weight", shape: [shape.headDimension],
            values: random(shape.headDimension, 7, 0.3).map { 1 + $0 })
    }
}
