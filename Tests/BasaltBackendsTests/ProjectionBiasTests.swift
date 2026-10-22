import BasaltCore
import Foundation
import Testing

@testable import BasaltBackends

/// Qwen2 puts a bias on its query, key and value projections; several
/// feed-forwards put one on the gate, the up and the down projections. Neither
/// says so in its header — the tensor is the announcement — and dropping the
/// term costs nothing that any downstream check can see: the shapes are
/// unchanged, the magnitudes are unchanged, and every logit is *nearly* right.
///
/// So these tests read what the block actually computed, from the two places a
/// bias is observable from outside it: the key/value cache, which holds the
/// projections verbatim, and a block wired so that its attention weights or its
/// feed-forward reduce to a closed form.
@Suite("Projection bias")
struct ProjectionBiasTests {
    private func dispatcher() -> BackendDispatcher {
        let (sut, _) = BackendDispatcher.discovering([ReferenceBackend.self])
        return sut
    }

    /// A cache that stores fp32, so a bias read back out of it is the bias and
    /// not the bias rounded to eleven significant bits.
    private func cache(
        for architecture: ArchitectureMetadata, capacity: Int
    ) throws -> InMemoryKeyValueCache {
        try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: architecture, capacity: capacity, storage: .none(.float32),
                budgetBytes: 1 << 20))
    }

    /// Runs block zero and hands back its output and the cache it filled.
    private func run(
        _ weights: ModelWeights, hidden: [Float], positions: [Int]
    ) throws -> (output: [Float], cache: InMemoryKeyValueCache) {
        let store = try cache(for: weights.architecture, capacity: positions.count)
        let width = weights.architecture.embeddingDimension
        let output = try TransformerLayer(layer: 0, of: weights, dispatcher: dispatcher())
            .forward(
                hidden: try TensorFixtures.float32(hidden, shape: [width, positions.count]),
                positions: positions, cache: store
            )
            .toFloat32Array()
        return (output, store)
    }

    /// One head's cached plane, in the layout ``KeyValueCache/read(_:layer:head:into:)``
    /// documents: keys as `length` rows of `headDimension`, values as
    /// `headDimension` rows of `length`.
    private func plane(
        _ which: KeyValuePlane, of store: InMemoryKeyValueCache, head: Int, length: Int,
        headDimension: Int
    ) throws -> [Float] {
        let shape =
            which == .keys
            ? try TensorShape([headDimension, length]) : try TensorShape([length, headDimension])
        var destination = MutableTensor(dataType: .float32, shape: shape)
        try store.read(which, layer: 0, head: head, into: &destination)
        return try destination.toFloat32Array()
    }

    // MARK: - Attention

    @Test func `a key and value bias arrive in the cache exactly`() throws {
        // The cache holds the key and value projections verbatim, so the bias
        // is directly readable: at position zero the rotation is the identity,
        // and a cache that stores fp32 rounds nothing away.
        var sut = HandBuiltModel(
            width: 8, heads: 2, keyValueHeads: 2, headDimension: 4, feedForward: 8)
        sut.addBlock(0, seed: 201)
        let plain = try sut.build()
        let keyBias: [Float] = [0.5, -1.25, 2, 0.125, -0.75, 1.5, -0.25, 3]
        let valueBias: [Float] = [-2, 0.25, 1.75, -0.5, 3.5, -1, 0.625, 2.25]
        sut.set("blk.0.attn_k.bias", shape: [8], values: keyBias)
        sut.set("blk.0.attn_v.bias", shape: [8], values: valueBias)
        let biased = try sut.build()

        let hidden = TensorFixtures.values(count: 8, seed: 21, scale: 0.5)
        let before = try run(plain, hidden: hidden, positions: [0])
        let after = try run(biased, hidden: hidden, positions: [0])

        for head in 0 ..< 2 {
            let keysBefore = try plane(
                .keys, of: before.cache, head: head, length: 1, headDimension: 4)
            let keysAfter = try plane(
                .keys, of: after.cache, head: head, length: 1, headDimension: 4)
            let valuesBefore = try plane(
                .values, of: before.cache, head: head, length: 1, headDimension: 4)
            let valuesAfter = try plane(
                .values, of: after.cache, head: head, length: 1, headDimension: 4)
            for element in 0 ..< 4 {
                let index = head * 4 + element
                #expect(
                    Tolerance.agree(
                        keysAfter[element] - keysBefore[element], keyBias[index], relative: 1e-5),
                    "key head \(head) element \(element)")
                #expect(
                    Tolerance.agree(
                        valuesAfter[element] - valuesBefore[element], valueBias[index],
                        relative: 1e-5),
                    "value head \(head) element \(element)")
            }
        }
    }

    @Test func `a query bias moves the attention logits by exactly its own dot product`() throws {
        // A query bias is the one that never reaches the cache, so it is
        // measured where it acts: on the scores. With a single head, two
        // positions, an identity output projection and no feed-forward, the
        // block's second row is `h + p·v₀ + (1 - p)·v₁` — so `p` is readable,
        // and `logit(p)` *is* the score difference. Adding `b` to the query
        // shifts that difference by `scale · rope(b) · (k₀ - k₁)` and by
        // nothing else, because the rotation is linear and the keys are
        // untouched.
        var sut = HandBuiltModel(
            width: 8, heads: 1, keyValueHeads: 1, headDimension: 8, feedForward: 8)
        sut.addBlock(0, seed: 202)
        sut.set("blk.0.attn_output.weight", shape: [8, 8], values: HandBuiltModel.identity(8))
        sut.set("blk.0.ffn_down.weight", shape: [8, 8], values: [Float](repeating: 0, count: 64))
        let plain = try sut.build()
        let queryBias: [Float] = [1, -0.5, 0.25, 2, -1.5, 0.75, -2.25, 0.5]
        sut.set("blk.0.attn_q.bias", shape: [8], values: queryBias)
        let biased = try sut.build()

        let hidden = TensorFixtures.values(count: 16, seed: 22, scale: 0.5)
        let before = try run(plain, hidden: hidden, positions: [0, 1])
        let after = try run(biased, hidden: hidden, positions: [0, 1])

        /// The weight the second row put on the first position, recovered from
        /// the block's own output.
        func attentionOnFirstPosition(
            _ result: (output: [Float], cache: InMemoryKeyValueCache)
        ) throws -> Float {
            let values = try plane(
                .values, of: result.cache, head: 0, length: 2, headDimension: 8)
            var numerator: Float = 0
            var denominator: Float = 0
            for element in 0 ..< 8 {
                let first = values[element * 2]
                let second = values[element * 2 + 1]
                let contributed = result.output[8 + element] - hidden[8 + element]
                // Least squares over the eight elements rather than a single
                // division, so an element where the two value vectors nearly
                // agree cannot dominate the answer.
                numerator += (contributed - second) * (first - second)
                denominator += (first - second) * (first - second)
            }
            return numerator / denominator
        }

        let plainWeight = try attentionOnFirstPosition(before)
        let biasedWeight = try attentionOnFirstPosition(after)
        #expect(plainWeight > 0.001 && plainWeight < 0.999, "the softmax was already saturated")
        let observed =
            Foundation.logf(biasedWeight / (1 - biasedWeight))
            - Foundation.logf(plainWeight / (1 - plainWeight))

        // The keys are the same in both runs — only the query carries a bias —
        // so one read of either cache is enough.
        let keys = try plane(.keys, of: before.cache, head: 0, length: 2, headDimension: 8)
        // The rotation is applied after the projection and is linear, so what
        // the bias becomes by the time it reaches the scores is the bias
        // rotated to the query's own position.
        let rotatedBias = try rotatedHead(queryBias, position: 1, headDimension: 8)
        var expected: Float = 0
        for element in 0 ..< 8 {
            expected += rotatedBias[element] * (keys[element] - keys[8 + element])
        }
        expected /= Float(8).squareRoot()

        #expect(abs(observed) > 1e-3, "the bias did not move the scores at all")
        #expect(
            Tolerance.agree(observed, expected, relative: 1e-3, absolute: 1e-4),
            "the scores moved by \(observed), the bias predicts \(expected)")
    }

    @Test func `an output projection bias lands on the residual once per token`() throws {
        // The bias no refusal ever detected: `attn_output.bias` was neither
        // implemented nor refused, so a checkpoint carrying one ran without it
        // and said nothing. With the feed-forward switched off the block's
        // output is the residual plus the projection, so the bias is the whole
        // difference between the two runs.
        var sut = HandBuiltModel(
            width: 8, heads: 2, keyValueHeads: 2, headDimension: 4, feedForward: 8)
        sut.addBlock(0, seed: 203)
        sut.set("blk.0.ffn_down.weight", shape: [8, 8], values: [Float](repeating: 0, count: 64))
        let plain = try sut.build()
        let bias: [Float] = [0.5, -1, 1.5, -2, 2.5, -0.25, 0.75, -1.75]
        sut.set("blk.0.attn_output.bias", shape: [8], values: bias)
        let biased = try sut.build()

        let hidden = TensorFixtures.values(count: 16, seed: 23, scale: 0.5)
        let before = try run(plain, hidden: hidden, positions: [0, 1])
        let after = try run(biased, hidden: hidden, positions: [0, 1])
        for token in 0 ..< 2 {
            for element in 0 ..< 8 {
                let index = token * 8 + element
                #expect(
                    Tolerance.agree(
                        after.output[index] - before.output[index], bias[element], relative: 1e-5),
                    "token \(token) element \(element)")
            }
        }
    }

    // MARK: - Feed-forward

    @Test func `the gate bias is added before the activation, and the others after`() throws {
        // The one ordering point in the feed-forward. `silu(Wx + b)` and
        // `silu(Wx) + b` are the same shape, the same magnitude and the same
        // kind of plausible; only one of them is the model. So the block is
        // wired down to a closed form — the up projection is a constant one, the
        // down projection is the identity — and the whole feed-forward is
        // written out by hand.
        var sut = HandBuiltModel(
            width: 8, heads: 2, keyValueHeads: 2, headDimension: 4, feedForward: 8)
        sut.addBlock(0, seed: 204)
        sut.set(
            "blk.0.attn_output.weight", shape: [8, 8], values: [Float](repeating: 0, count: 64))
        sut.set("blk.0.ffn_up.weight", shape: [8, 8], values: [Float](repeating: 0, count: 64))
        sut.set("blk.0.ffn_up.bias", shape: [8], values: [Float](repeating: 1, count: 8))
        sut.set("blk.0.ffn_down.weight", shape: [8, 8], values: HandBuiltModel.identity(8))
        let gateBias: [Float] = [1.5, -1, 0.5, -2, 2.5, -0.25, 0.75, -1.75]
        let downBias: [Float] = [-0.5, 0.25, -1.5, 1, 0.125, -2, 0.375, 1.25]
        sut.set("blk.0.ffn_gate.bias", shape: [8], values: gateBias)
        sut.set("blk.0.ffn_down.bias", shape: [8], values: downBias)
        let weights = try sut.build()

        let hidden = TensorFixtures.values(count: 8, seed: 24, scale: 0.5)
        let result = try run(weights, hidden: hidden, positions: [0])

        let feedForwardGain = try #require(
            sut.tensors.first { $0.name == "blk.0.ffn_norm.weight" }
        )
        .values
        let gateWeights = try #require(
            sut.tensors.first { $0.name == "blk.0.ffn_gate.weight" }
        )
        .values
        // Attention contributes nothing, so what the feed-forward normalises is
        // the residual it was handed.
        let normalised = rootMeanSquareNormalise(hidden, gain: feedForwardGain)
        func silu(_ x: Float) -> Float { x / (1 + Foundation.expf(-x)) }
        for output in 0 ..< 8 {
            var gate: Float = 0
            for element in 0 ..< 8 { gate += normalised[element] * gateWeights[output * 8 + element] }
            let expected = hidden[output] + silu(gate + gateBias[output]) + downBias[output]
            let misordered = hidden[output] + silu(gate) + gateBias[output] + downBias[output]
            #expect(
                Tolerance.agree(result.output[output], expected, relative: 1e-5),
                "element \(output) is \(result.output[output]), expected \(expected)")
            #expect(
                !Tolerance.agree(result.output[output], misordered, relative: 1e-4),
                "adding the gate bias after the activation would have matched too")
        }
    }
}
