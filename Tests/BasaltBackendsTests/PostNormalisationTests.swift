import BasaltCore
import Foundation
import Testing

@testable import BasaltBackends

/// Gemma2, Gemma3 and OLMo2 wrap each sub-block in a *second* normalisation:
/// `x + norm_post(attn(norm_pre(x)))` rather than `x + attn(norm_pre(x))`.
///
/// Loading such a checkpoint and skipping the extra term costs nothing visible.
/// The shapes are a llama's, every tensor resolves, no value goes non-finite,
/// and the magnitudes stay in range because the *pre*-normalisations are still
/// there. So these tests do not ask whether the checkpoint loads. They ask
/// whether the residual stream carries the normalised sub-block output, and
/// they distinguish that from the two ways of getting it nearly right:
/// normalising the sum instead of the term, and not normalising at all.
@Suite("Per-layer post-normalisation")
struct PostNormalisationTests {
    private let width = 8
    private let tokens = 2

    private func dispatcher() -> BackendDispatcher {
        let (sut, _) = BackendDispatcher.discovering([ReferenceBackend.self])
        return sut
    }

    private func model() -> HandBuiltModel {
        var model = HandBuiltModel(
            width: width, heads: 2, keyValueHeads: 2, headDimension: 4, feedForward: 8)
        model.addBlock(0, seed: 101)
        return model
    }

    /// Runs block zero over a fresh cache and returns its output.
    private func run(_ weights: ModelWeights, hidden: [Float]) throws -> [Float] {
        let cache = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: weights.architecture, capacity: tokens, budgetBytes: 1 << 20))
        return try TransformerLayer(layer: 0, of: weights, dispatcher: dispatcher())
            .forward(
                hidden: try TensorFixtures.float32(hidden, shape: [width, tokens]),
                positions: Array(0 ..< tokens), cache: cache
            )
            .toFloat32Array()
    }

    /// A gain no two elements of which agree, so that a normalisation applied
    /// over the wrong axis or in the wrong place cannot coincide with the right
    /// one.
    private let gain: [Float] = [0.5, 1.5, 0.75, 2, 1.25, 0.25, 1.75, 1]

    @Test func `the attention output reaches the residual normalised`() throws {
        var sut = model()
        // The feed-forward is switched off so the block's output is exactly the
        // residual plus what attention contributed. Leaving it on would mean
        // subtracting a term computed by the code under test, which proves
        // nothing about the code under test.
        sut.set("blk.0.ffn_down.weight", shape: [8, 8], values: [Float](repeating: 0, count: 64))
        let plain = try sut.build()
        sut.set("blk.0.post_attention_norm.weight", shape: [width], values: gain)
        let posted = try sut.build()

        let hidden = TensorFixtures.values(count: width * tokens, seed: 7, scale: 0.5)
        let before = try run(plain, hidden: hidden)
        let after = try run(posted, hidden: hidden)

        for token in 0 ..< tokens {
            let rows = (token * width) ..< ((token + 1) * width)
            let residual = Array(hidden[rows])
            // What attention contributed, recovered from the run that does not
            // normalise it: the block adds the projection to the residual, so
            // the difference *is* the projection.
            let contributed = zip(Array(before[rows]), residual).map(-)
            let expected = zip(residual, rootMeanSquareNormalise(contributed, gain: gain)).map(+)
            // The near-miss this test exists to rule out: normalising the sum
            // rather than the term. Same primitive, same gain, same row length,
            // fluent output, different model.
            let wrong = rootMeanSquareNormalise(Array(before[rows]), gain: gain)
            for index in 0 ..< width {
                #expect(
                    Tolerance.agree(after[rows.lowerBound + index], expected[index], relative: 1e-5),
                    "token \(token) element \(index) is \(after[rows.lowerBound + index])")
            }
            #expect(
                zip(Array(after[rows]), wrong).contains { !Tolerance.agree($0, $1, relative: 1e-3) },
                "normalising the residual sum would have given the same answer")
            #expect(
                zip(Array(after[rows]), Array(before[rows]))
                    .contains {
                        !Tolerance.agree($0, $1, relative: 1e-3)
                    }, "the term made no difference, so nothing was applied")
        }
    }

    @Test func `the feed-forward output reaches the residual normalised`() throws {
        var sut = model()
        // Attention switched off this time, for the same reason.
        sut.set(
            "blk.0.attn_output.weight", shape: [8, 8], values: [Float](repeating: 0, count: 64))
        let plain = try sut.build()
        sut.set("blk.0.ffn_post_norm.weight", shape: [width], values: gain)
        let posted = try sut.build()

        let hidden = TensorFixtures.values(count: width * tokens, seed: 8, scale: 0.5)
        let before = try run(plain, hidden: hidden)
        let after = try run(posted, hidden: hidden)

        for token in 0 ..< tokens {
            let rows = (token * width) ..< ((token + 1) * width)
            let residual = Array(hidden[rows])
            let contributed = zip(Array(before[rows]), residual).map(-)
            let expected = zip(residual, rootMeanSquareNormalise(contributed, gain: gain)).map(+)
            for index in 0 ..< width {
                #expect(
                    Tolerance.agree(after[rows.lowerBound + index], expected[index], relative: 1e-5),
                    "token \(token) element \(index) is \(after[rows.lowerBound + index])")
            }
            #expect(
                zip(Array(after[rows]), Array(before[rows]))
                    .contains {
                        !Tolerance.agree($0, $1, relative: 1e-3)
                    }, "the term made no difference, so nothing was applied")
        }
    }

    @Test func `llama.cpp's other spelling of the feed-forward post-norm is honoured`() throws {
        // llama.cpp writes `blk.N.post_ffw_norm.weight` for Gemma2 and Gemma3;
        // `ffn_post_norm` is the spelling some other converters use. Both are
        // the same term, and a runtime that knew only one would run the other
        // checkpoint one normalisation short.
        var sut = model()
        sut.set(
            "blk.0.attn_output.weight", shape: [8, 8], values: [Float](repeating: 0, count: 64))
        let plain = try sut.build()
        sut.set("blk.0.post_ffw_norm.weight", shape: [width], values: gain)
        let posted = try sut.build()

        let hidden = TensorFixtures.values(count: width * tokens, seed: 9, scale: 0.5)
        let before = try run(plain, hidden: hidden)
        let after = try run(posted, hidden: hidden)

        for token in 0 ..< tokens {
            let rows = (token * width) ..< ((token + 1) * width)
            let residual = Array(hidden[rows])
            let contributed = zip(Array(before[rows]), residual).map(-)
            let expected = zip(residual, rootMeanSquareNormalise(contributed, gain: gain)).map(+)
            for index in 0 ..< width {
                #expect(
                    Tolerance.agree(after[rows.lowerBound + index], expected[index], relative: 1e-5))
            }
        }
    }

    @Test func `the Hugging Face sandwich names the pre-feed-forward norm apart`() throws {
        // The trap this resolution exists for. A llama calls the normalisation
        // *before* its feed-forward `post_attention_layernorm`; a Gemma calls
        // the one *after its attention* by that same name and puts
        // `pre_feedforward_layernorm` before the feed-forward. Reading a Gemma
        // with a llama's table would normalise the attention output twice and
        // the feed-forward input not at all — every tensor resolved, nothing
        // missing, wrong model.
        var sut = HandBuiltModel(
            width: width, heads: 2, keyValueHeads: 2, headDimension: 4, feedForward: 8)
        sut.addBlock(0, seed: 102)
        let block = [
            "attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_norm",
            "ffn_gate", "ffn_up", "ffn_down"
        ]
        let huggingFace = [
            "input_layernorm", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
            "self_attn.o_proj", "pre_feedforward_layernorm", "mlp.gate_proj", "mlp.up_proj",
            "mlp.down_proj"
        ]
        var renamed = HandBuiltModel(
            width: width, heads: 2, keyValueHeads: 2, headDimension: 4, feedForward: 8)
        for (gguf, face) in zip(block, huggingFace) {
            guard let tensor = sut.tensors.first(where: { $0.name == "blk.0.\(gguf).weight" })
            else { continue }
            renamed.set(
                "model.layers.0.\(face).weight", shape: tensor.shape, values: tensor.values)
        }
        // The name a llama uses for its pre-feed-forward norm, here meaning the
        // post-attention one.
        renamed.set(
            "model.layers.0.post_attention_layernorm.weight", shape: [width], values: gain)

        let names = try LayerTensorNames(layer: 0, in: try renamed.build())
        #expect(names.feedForwardNorm == "model.layers.0.pre_feedforward_layernorm.weight")
        #expect(names.attentionPostNorm == "model.layers.0.post_attention_layernorm.weight")

        // And a plain llama, which has no `pre_feedforward_layernorm`, still
        // reads `post_attention_layernorm` as the feed-forward's own gain and
        // gains no post-normalisation it was not trained with.
        var plain = HandBuiltModel(
            width: width, heads: 2, keyValueHeads: 2, headDimension: 4, feedForward: 8)
        for (gguf, face) in zip(block, huggingFace) {
            guard let tensor = sut.tensors.first(where: { $0.name == "blk.0.\(gguf).weight" })
            else { continue }
            let name = face == "pre_feedforward_layernorm" ? "post_attention_layernorm" : face
            plain.set("model.layers.0.\(name).weight", shape: tensor.shape, values: tensor.values)
        }
        let llama = try LayerTensorNames(layer: 0, in: try plain.build())
        #expect(llama.feedForwardNorm == "model.layers.0.post_attention_layernorm.weight")
        #expect(llama.attentionPostNorm == nil)
    }
}
