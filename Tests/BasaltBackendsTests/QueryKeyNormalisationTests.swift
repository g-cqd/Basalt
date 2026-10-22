import BasaltCore
import Foundation
import Testing

@testable import BasaltBackends

/// Gemma3 and Qwen3 normalise each *head* of the query and key projections
/// before rotating them. Two things about that are easy to get wrong and
/// invisible afterwards.
///
/// The first is the axis. A projected query is `[heads · headDimension,
/// tokens]`, and ``NormalisationRequest`` takes its row length from the leading
/// extent — so the obvious call normalises over the whole concatenation of
/// heads rather than over each head. That produces one scale where there should
/// be `heads` of them, which is fluent and wrong in exactly the way a head with
/// an unusual magnitude gets flattened into its neighbours.
///
/// The second is the order. RoPE is an orthogonal map per head, so it preserves
/// the norm — which means with a *uniform* gain, normalising before and after
/// the rotation give the same answer and no test would notice. With a
/// non-uniform gain they differ, and the checkpoints that ship this tensor ship
/// a non-uniform one.
///
/// So the gains here are deliberately non-uniform, and the observations are of
/// the cache, which holds the key projection after both terms have been applied
/// to it.
@Suite("QK normalisation")
struct QueryKeyNormalisationTests {
    private let headDimension = 4
    private let heads = 2
    private let width = 8

    /// No two elements alike: a gain that was uniform would make the rotation
    /// commute with the normalisation and hide the ordering entirely.
    private let gain: [Float] = [0.5, 2, 1.25, 0.75]

    private func dispatcher() -> BackendDispatcher {
        let (sut, _) = BackendDispatcher.discovering([ReferenceBackend.self])
        return sut
    }

    private func run(
        _ weights: ModelWeights, hidden: [Float], positions: [Int]
    ) throws -> (output: [Float], cache: InMemoryKeyValueCache) {
        let store = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: weights.architecture, capacity: positions.count,
                storage: .none(.float32), budgetBytes: 1 << 20))
        let output = try TransformerLayer(layer: 0, of: weights, dispatcher: dispatcher())
            .forward(
                hidden: try TensorFixtures.float32(hidden, shape: [width, positions.count]),
                positions: positions, cache: store
            )
            .toFloat32Array()
        return (output, store)
    }

    /// One head's cached keys, `length` rows of `headDimension`.
    private func keys(
        of store: InMemoryKeyValueCache, head: Int, length: Int
    ) throws -> [Float] {
        var destination = MutableTensor(
            dataType: .float32, shape: try TensorShape([headDimension, length]))
        try store.read(.keys, layer: 0, head: head, into: &destination)
        return try destination.toFloat32Array()
    }

    /// One head's cached values, `headDimension` rows of `length`.
    private func values(
        of store: InMemoryKeyValueCache, head: Int, length: Int
    ) throws -> [Float] {
        var destination = MutableTensor(
            dataType: .float32, shape: try TensorShape([length, headDimension]))
        try store.read(.values, layer: 0, head: head, into: &destination)
        return try destination.toFloat32Array()
    }

    private func model(seed: UInt64) -> HandBuiltModel {
        var model = HandBuiltModel(
            width: width, heads: heads, keyValueHeads: heads, headDimension: headDimension,
            feedForward: 8)
        model.addBlock(0, seed: seed)
        return model
    }

    @Test func `keys are normalised per head, and before the rotation`() throws {
        var sut = model(seed: 301)
        let plain = try sut.build()
        sut.set("blk.0.attn_k_norm.weight", shape: [headDimension], values: gain)
        let normalised = try sut.build()

        let hidden = TensorFixtures.values(count: width, seed: 31, scale: 0.5)
        // Position zero first: the rotation is the identity there, so the cache
        // hands back the key projection itself and the test knows what the
        // normalisation is being applied *to*.
        let raw = try run(plain, hidden: hidden, positions: [0])
        // Then the same token at a position where the rotation actually turns
        // something, which is what makes the ordering observable at all.
        let after = try run(normalised, hidden: hidden, positions: [1])

        for head in 0 ..< heads {
            let before = try keys(of: raw.cache, head: head, length: 1)
            let observed = try keys(of: after.cache, head: head, length: 1)
            let expected = try rotatedHead(
                rootMeanSquareNormalise(before, gain: gain), position: 1,
                headDimension: headDimension)
            // Normalising after the rotation instead: same primitive, same
            // gain, same shape, and a different model.
            let misordered = rootMeanSquareNormalise(
                try rotatedHead(before, position: 1, headDimension: headDimension), gain: gain)
            for element in 0 ..< headDimension {
                #expect(
                    Tolerance.agree(observed[element], expected[element], relative: 1e-5),
                    "head \(head) element \(element) is \(observed[element])")
            }
            #expect(
                zip(observed, misordered).contains { !Tolerance.agree($0, $1, relative: 1e-3) },
                "head \(head): normalising after the rotation would have matched too")
            #expect(
                zip(observed, before).contains { !Tolerance.agree($0, $1, relative: 1e-3) },
                "head \(head): the gain made no difference, so nothing was applied")
        }
    }

    @Test func `each head gets its own scale, not one shared across the row`() throws {
        // The axis, asserted where it is visible. One head of the key
        // projection is scaled up by a factor of ten and the other is left
        // alone; per-head normalisation removes the difference and a single
        // scale over the whole row does not. The two heads then differ by the
        // gain and nothing else, which is a property no row-wise normalisation
        // can produce.
        var sut = model(seed: 302)
        guard let keyWeights = sut.tensors.first(where: { $0.name == "blk.0.attn_k.weight" })
        else { return }
        var scaled = keyWeights.values
        // Rows are output channels, and the second head owns the second half of
        // them, so scaling those rows scales that head's projection alone.
        for row in headDimension ..< (2 * headDimension) {
            for column in 0 ..< width { scaled[row * width + column] *= 10 }
        }
        sut.set("blk.0.attn_k.weight", shape: keyWeights.shape, values: scaled)
        sut.set(
            "blk.0.attn_k_norm.weight", shape: [headDimension],
            values: [Float](repeating: 1, count: headDimension))
        let weights = try sut.build()

        let hidden = TensorFixtures.values(count: width, seed: 32, scale: 0.5)
        let result = try run(weights, hidden: hidden, positions: [0])
        let first = try keys(of: result.cache, head: 0, length: 1)
        let second = try keys(of: result.cache, head: 1, length: 1)

        // Both heads come out at unit root-mean-square, which is the definition
        // of having been normalised over their own width.
        for plane in [first, second] {
            let mean = plane.reduce(0) { $0 + $1 * $1 } / Float(headDimension)
            #expect(
                Tolerance.agree(mean.squareRoot(), 1, relative: 1e-4),
                "a head came out at \(mean.squareRoot()) rather than unit RMS")
        }
        // And the scaling that was applied to one of them is gone: the second
        // head is its own direction, not ten times the first.
        let secondMagnitude = second.reduce(0) { $0 + abs($1) }
        #expect(secondMagnitude < 10 * first.reduce(0) { $0 + abs($1) })
    }

    @Test func `the query gain is applied to queries and to nothing else`() throws {
        // A query normalisation never reaches the cache, so it is measured
        // where it acts. The block is wired so that the second row's output is
        // `h + p·v₀ + (1 - p)·v₁` per head — identity output projection, no
        // feed-forward — and both tokens sit at position zero so the rotation is
        // the identity and the query is exactly `norm(Wx)`. Everything the
        // softmax needs is then either known or readable from the cache.
        var sut = model(seed: 303)
        let keyWeights = try #require(
            sut.tensors.first { $0.name == "blk.0.attn_k.weight" })
        // Queries and keys from the same weights, so the cache's keys are also
        // the raw queries and the expectation needs no second recovery.
        sut.set("blk.0.attn_q.weight", shape: keyWeights.shape, values: keyWeights.values)
        sut.set("blk.0.attn_output.weight", shape: [8, 8], values: HandBuiltModel.identity(8))
        sut.set("blk.0.ffn_down.weight", shape: [8, 8], values: [Float](repeating: 0, count: 64))
        let plain = try sut.build()
        sut.set("blk.0.attn_q_norm.weight", shape: [headDimension], values: gain)
        let normalised = try sut.build()

        let hidden = TensorFixtures.values(count: width * 2, seed: 33, scale: 0.5)
        let before = try run(plain, hidden: hidden, positions: [0, 0])
        let after = try run(normalised, hidden: hidden, positions: [0, 0])

        let scale = 1 / Float(headDimension).squareRoot()
        for head in 0 ..< heads {
            let raw = try keys(of: before.cache, head: head, length: 2)
            #expect(
                try keys(of: after.cache, head: head, length: 2) == raw,
                "head \(head): the query gain reached the keys")

            let plane = try values(of: after.cache, head: head, length: 2)
            let query = rootMeanSquareNormalise(
                Array(raw[headDimension ..< (2 * headDimension)]), gain: gain)
            var first: Float = 0
            var second: Float = 0
            for element in 0 ..< headDimension {
                first += query[element] * raw[element]
                second += query[element] * raw[headDimension + element]
            }
            let weight = 1 / (1 + Foundation.expf(scale * (second - first)))
            for element in 0 ..< headDimension {
                let index = width + head * headDimension + element
                let expected =
                    hidden[index] + weight * plane[element * 2]
                    + (1 - weight) * plane[element * 2 + 1]
                #expect(
                    Tolerance.agree(after.output[index], expected, relative: 1e-4),
                    "head \(head) element \(element) is \(after.output[index])")
                #expect(
                    !Tolerance.agree(after.output[index], before.output[index], relative: 1e-5),
                    "the gain made no difference, so nothing was applied")
            }
        }
    }
}
