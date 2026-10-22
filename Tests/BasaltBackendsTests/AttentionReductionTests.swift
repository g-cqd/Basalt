import BasaltCore
import Foundation
import Testing

@testable import BasaltBackends

/// The attention reduction against a dot product written out in this file.
///
/// **Why the real checkpoints cannot cover this.** SmolLM2 has a head 64 wide
/// and is prefilled at lengths in the hundreds — every extent a vectorised
/// reduction would split into whole four-element groups. A reduction that
/// dropped its final partial group would be exactly right on every fixture the
/// suite owns and wrong on the next checkpoint with a head width of 6, 10 or
/// 80. So the widths and the lengths here are deliberately awkward, and the
/// expectation is arithmetic this file performs itself rather than a second
/// call into the thing being checked.
///
/// **How the reduction is made observable.** A block's output is its input plus
/// the attention path plus the feed-forward path, and only the middle term is
/// under test. So the fixture sets the output projection to the identity and
/// every feed-forward weight to zero: the feed-forward then contributes
/// `silu(0) · 0 = 0`, the output projection is a no-op, and `output - hidden` is
/// the reduction's result and nothing else.
///
/// The normalisation, the projections and the rotation are reached for through
/// ``ReferenceBackend`` rather than transcribed, because they are not what is
/// being checked and ``ReferenceBackendElementwiseTests`` already pins each of
/// them against its own definition. The softmax and the two contractions are
/// written out below.
@Suite("Attention reduction")
struct AttentionReductionTests {
    private func dispatcher() -> BackendDispatcher {
        let (sut, _) = BackendDispatcher.discovering([ReferenceBackend.self])
        return sut
    }

    /// A one-block model whose attention output is readable by subtraction.
    ///
    /// - Complexity: O(*weights*), one temporary file.
    private func fixture(
        heads: Int, keyValueHeads: Int, headDimension: Int, seed: UInt64
    ) throws -> (weights: ModelWeights, architecture: ArchitectureMetadata) {
        let width = heads * headDimension
        let keyWidth = keyValueHeads * headDimension
        let feedForward = 8
        var model = HandBuiltModel(
            width: width, heads: heads, keyValueHeads: keyValueHeads,
            headDimension: headDimension, feedForward: feedForward)
        model.set(
            "blk.0.attn_norm.weight", shape: [width],
            values: [Float](repeating: 1, count: width))
        model.set(
            "blk.0.attn_q.weight", shape: [width, width],
            values: TensorFixtures.values(count: width * width, seed: seed, scale: 0.5))
        model.set(
            "blk.0.attn_k.weight", shape: [width, keyWidth],
            values: TensorFixtures.values(count: width * keyWidth, seed: seed &+ 1, scale: 0.5))
        model.set(
            "blk.0.attn_v.weight", shape: [width, keyWidth],
            values: TensorFixtures.values(count: width * keyWidth, seed: seed &+ 2, scale: 0.5))
        // The identity, so the reduction's output reaches the residual stream
        // untransformed.
        model.set(
            "blk.0.attn_output.weight", shape: [width, width],
            values: HandBuiltModel.identity(width))
        // A feed-forward that contributes nothing: `down` is zero, so whatever
        // the gate and the up projection produce is multiplied away.
        model.set(
            "blk.0.ffn_norm.weight", shape: [width],
            values: [Float](repeating: 1, count: width))
        model.set(
            "blk.0.ffn_gate.weight", shape: [width, feedForward],
            values: [Float](repeating: 0, count: width * feedForward))
        model.set(
            "blk.0.ffn_up.weight", shape: [width, feedForward],
            values: [Float](repeating: 0, count: width * feedForward))
        model.set(
            "blk.0.ffn_down.weight", shape: [feedForward, width],
            values: [Float](repeating: 0, count: feedForward * width))
        return (try model.build(), model.architecture)
    }

    /// An fp32 cache, so the expectation is not competing with fp16 rounding on
    /// a question that has nothing to do with precision.
    private func cache(
        for architecture: ArchitectureMetadata, capacity: Int
    ) throws -> InMemoryKeyValueCache {
        try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: architecture, capacity: capacity, storage: .none(.float32),
                budgetBytes: 1 << 30))
    }

    private func project(
        _ input: [Float], by weights: TensorView, rows: Int, tokens: Int, inner: Int
    ) throws -> [Float] {
        let request = try MatrixMultiplyRequest(
            input: try TensorFixtures.float32(input, shape: [inner, tokens]), weights: weights)
        var output = MutableTensor(
            dataType: .float32, shape: try TensorShape([rows, tokens]))
        try ReferenceBackend().matrixMultiply(request, into: &output)
        return try output.toFloat32Array()
    }

    private func rotate(
        _ values: [Float], positions: [Int], heads: Int, headDimension: Int
    ) throws -> [Float] {
        let request = try RotaryRequest(
            input: try TensorFixtures.float32(
                values, shape: [heads * headDimension, positions.count]),
            headDimension: headDimension, headCount: heads, positions: positions,
            theta: 10_000, pairing: .interleaved)
        var output = MutableTensor(
            dataType: .float32,
            shape: try TensorShape([heads * headDimension, positions.count]))
        try ReferenceBackend().rotaryEmbedding(request, into: &output)
        return try output.toFloat32Array()
    }

    /// Scaled dot-product attention, transcribed.
    ///
    /// Grouped queries are resolved by integer division, causal masking by the
    /// same offset rule the engine documents, and every sum is written as a
    /// loop. Nothing here is shared with the code it judges.
    ///
    /// `queries`: `tokens` rows of `heads · headDimension`, already rotated.
    /// `keys`: `length` rows of `keyValueHeads · headDimension`, oldest first.
    /// `values`: the same shape as `keys`.
    /// `Complexity`: O(*tokens* · *heads* · *length* · *headDimension*).
    private func attend(
        queries: [Float], keys: [Float], values: [Float], tokens: Int, length: Int,
        heads: Int, keyValueHeads: Int, headDimension: Int
    ) -> [Float] {
        let scale = 1 / Float(headDimension).squareRoot()
        let causalOffset = length - tokens
        var output = [Float](repeating: 0, count: tokens * heads * headDimension)
        let group = heads / keyValueHeads
        for token in 0 ..< tokens {
            for head in 0 ..< heads {
                let keyValueHead = head / group
                let queryBase = token * heads * headDimension + head * headDimension

                var scores = [Float](repeating: 0, count: length)
                for key in 0 ..< length {
                    let keyBase =
                        key * keyValueHeads * headDimension
                        + keyValueHead * headDimension
                    var total: Float = 0
                    for element in 0 ..< headDimension {
                        total += queries[queryBase + element] * keys[keyBase + element]
                    }
                    scores[key] = total * scale
                }

                let limit = min(length, token + causalOffset + 1)
                var maximum = -Float.infinity
                for key in 0 ..< limit { maximum = max(maximum, scores[key]) }
                var total: Float = 0
                for key in 0 ..< limit {
                    scores[key] = expf(scores[key] - maximum)
                    total += scores[key]
                }
                for key in 0 ..< limit { scores[key] /= total }
                for key in limit ..< length { scores[key] = 0 }

                for element in 0 ..< headDimension {
                    var sum: Float = 0
                    for key in 0 ..< length {
                        let valueBase =
                            key * keyValueHeads * headDimension
                            + keyValueHead * headDimension
                        sum += scores[key] * values[valueBase + element]
                    }
                    output[queryBase + element] = sum
                }
            }
        }
        return output
    }

    /// Head widths and prompt lengths chosen so that neither is a multiple of
    /// four: 6 and 10 straddle a four-element group, 5 and 7 positions straddle
    /// a four-position one, and 8 with 4 is the aligned control that must not
    /// regress either.
    @Test(arguments: [(6, 3), (6, 5), (10, 7), (8, 4), (2, 1)])
    func `the reduction equals a dot product written out, at awkward widths`(
        headDimension: Int, tokens: Int
    ) throws {
        let heads = 3
        let keyValueHeads = 1
        let (weights, architecture) = try fixture(
            heads: heads, keyValueHeads: keyValueHeads, headDimension: headDimension, seed: 21)
        let layer = try TransformerLayer(layer: 0, of: weights, dispatcher: dispatcher())
        let width = architecture.embeddingDimension
        let hidden = TensorFixtures.values(count: width * tokens, seed: 99, scale: 0.7)

        let store = try cache(for: architecture, capacity: tokens + 4)
        let produced =
            try layer.forward(
                hidden: try TensorFixtures.float32(hidden, shape: [width, tokens]),
                positions: Array(0 ..< tokens), cache: store
            )
            .toFloat32Array()

        // The same inputs, recomputed here.
        var normalised: [Float] = []
        for token in 0 ..< tokens {
            normalised += rootMeanSquareNormalise(
                Array(hidden[(token * width) ..< ((token + 1) * width)]))
        }
        let keyWidth = keyValueHeads * headDimension
        let queries = try rotate(
            try project(
                normalised, by: try weights.view(of: "blk.0.attn_q.weight"), rows: width,
                tokens: tokens, inner: width),
            positions: Array(0 ..< tokens), heads: heads, headDimension: headDimension)
        let keys = try rotate(
            try project(
                normalised, by: try weights.view(of: "blk.0.attn_k.weight"), rows: keyWidth,
                tokens: tokens, inner: width),
            positions: Array(0 ..< tokens), heads: keyValueHeads, headDimension: headDimension)
        let values = try project(
            normalised, by: try weights.view(of: "blk.0.attn_v.weight"), rows: keyWidth,
            tokens: tokens, inner: width)

        let expected = attend(
            queries: queries, keys: keys, values: values, tokens: tokens, length: tokens,
            heads: heads, keyValueHeads: keyValueHeads, headDimension: headDimension)

        for index in 0 ..< (width * tokens) {
            let attended = produced[index] - hidden[index]
            #expect(
                abs(attended - expected[index]) <= 2e-5 * max(abs(expected[index]), 1),
                "element \(index), headDimension \(headDimension), \(tokens) tokens: \(attended) against \(expected[index])"
            )
        }
    }

    /// The same check one token at a time over a cache whose length is not a
    /// multiple of four, which is the shape a decode step actually has and the
    /// one where a reduction split by position gets its tail wrong.
    @Test(arguments: [6, 8, 10])
    func `a decode step over an unaligned cache length agrees with the same dot product`(
        headDimension: Int
    ) throws {
        let heads = 2
        let keyValueHeads = 2
        let prefill = 5
        let (weights, architecture) = try fixture(
            heads: heads, keyValueHeads: keyValueHeads, headDimension: headDimension, seed: 33)
        let layer = try TransformerLayer(layer: 0, of: weights, dispatcher: dispatcher())
        let width = architecture.embeddingDimension
        let keyWidth = keyValueHeads * headDimension
        let store = try cache(for: architecture, capacity: prefill + 4)

        // Five positions in, then three more one at a time — cache lengths of
        // 6, 7 and 8 in turn.
        var history = TensorFixtures.values(count: width * prefill, seed: 41, scale: 0.7)
        _ = try layer.forward(
            hidden: try TensorFixtures.float32(history, shape: [width, prefill]),
            positions: Array(0 ..< prefill), cache: store)

        for step in 0 ..< 3 {
            let position = prefill + step
            let row = TensorFixtures.values(
                count: width, seed: UInt64(70 + step), scale: 0.7)
            history += row
            let produced =
                try layer.forward(
                    hidden: try TensorFixtures.float32(row, shape: [width, 1]),
                    positions: [position], cache: store
                )
                .toFloat32Array()

            let length = position + 1
            var normalised: [Float] = []
            for token in 0 ..< length {
                normalised += rootMeanSquareNormalise(
                    Array(history[(token * width) ..< ((token + 1) * width)]))
            }
            let keys = try rotate(
                try project(
                    normalised, by: try weights.view(of: "blk.0.attn_k.weight"), rows: keyWidth,
                    tokens: length, inner: width),
                positions: Array(0 ..< length), heads: keyValueHeads,
                headDimension: headDimension)
            let values = try project(
                normalised, by: try weights.view(of: "blk.0.attn_v.weight"), rows: keyWidth,
                tokens: length, inner: width)
            let lastRow = Array(normalised[((length - 1) * width) ..< (length * width)])
            let queries = try rotate(
                try project(
                    lastRow, by: try weights.view(of: "blk.0.attn_q.weight"), rows: width,
                    tokens: 1, inner: width),
                positions: [position], heads: heads, headDimension: headDimension)

            let expected = attend(
                queries: queries, keys: keys, values: values, tokens: 1, length: length,
                heads: heads, keyValueHeads: keyValueHeads, headDimension: headDimension)
            for index in 0 ..< width {
                let attended = produced[index] - row[index]
                #expect(
                    abs(attended - expected[index]) <= 2e-5 * max(abs(expected[index]), 1),
                    "element \(index), headDimension \(headDimension), length \(length): \(attended) against \(expected[index])"
                )
            }
        }
    }
}
