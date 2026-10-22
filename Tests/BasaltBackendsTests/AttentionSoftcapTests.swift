import BasaltCore
import Foundation
import Testing

@testable import BasaltBackends

/// Gemma 2 squashes every attention score through a `tanh` before the softmax
/// sees it, and the term is one word away from the cap on the final logits and
/// nothing like it.
///
/// The final cap is strictly increasing over a finished logit row, so it cannot
/// move an argmax and only a sampler notices. This one is applied *between* the
/// scores and their exponential, where what matters is not the order of the
/// scores but the **gaps** between them — and `cap · tanh(x / cap)` compresses
/// large gaps far more than small ones. Two scores 6 apart at a cap of 3 come
/// out barely 1 apart. So the attention weights change, the mixture of values
/// changes, the residual stream changes, and a greedy decode changes. A Gemma 2
/// run without the term attends much more sharply than the checkpoint means to,
/// in every head of every block.
///
/// Which makes "it loads" and "it is finite" both worthless as evidence. Each
/// test here recomputes the weight the softmax should have produced from scores
/// the test derived itself, and checks the block's output against that.
@Suite("Attention softcapping")
struct AttentionSoftcapTests {
    private let headDimension = 4
    private let heads = 2
    private let width = 8

    private func dispatcher() -> BackendDispatcher {
        let (sut, _) = BackendDispatcher.discovering([ReferenceBackend.self])
        return sut
    }

    /// `cap · tanh(x / cap)`, transcribed rather than reached for, so that the
    /// expectation and the thing it checks share no call.
    private func squash(_ value: Float, cap: Float) -> Float {
        cap * Foundation.tanhf(value / cap)
    }

    // MARK: - The primitive

    @Test func `the reference softmax squashes the scaled score, not the raw one`() throws {
        // The order is the whole contract: scale first, cap second. Both
        // references agree — llama.cpp scales the queries and then runs
        // `ggml_scale`/`ggml_tanh`/`ggml_scale` over the scores before
        // `ggml_soft_max_ext`, and `transformers`' Gemma2 multiplies by
        // `self.scaling` before dividing by the cap. Capping first is the same
        // three operations at the wrong magnitude, and it produces a finite,
        // plausible, different distribution.
        let scores: [Float] = [6, -2, 1.5, 0]
        let scale: Float = 0.5
        let cap: Float = 3
        let request = try SoftmaxRequest(
            input: try TensorFixtures.float32(scores, shape: [4, 1]), scale: scale, softcap: cap)
        var output = MutableTensor(dataType: .float32, shape: try TensorShape([4, 1]))
        try ReferenceBackend().softmax(request, into: &output)
        let observed = try output.toFloat32Array()

        let capped = scores.map { squash($0 * scale, cap: cap) }
        let total = capped.reduce(0) { $0 + Foundation.expf($1) }
        // The order the other way round, which is the mistake this pins.
        let misordered = scores.map { squash($0, cap: cap) * scale }
        let wrongTotal = misordered.reduce(0) { $0 + Foundation.expf($1) }

        for index in 0 ..< 4 {
            #expect(
                Tolerance.agree(
                    observed[index], Foundation.expf(capped[index]) / total, relative: 1e-5),
                "position \(index) is \(observed[index])")
            #expect(
                !Tolerance.agree(
                    observed[index], Foundation.expf(misordered[index]) / wrongTotal,
                    relative: 1e-3),
                "capping before scaling would have matched at position \(index) too")
        }
    }

    @Test func `a cap compresses the gaps between scores rather than clipping them`() throws {
        // What makes this term invisible to a bound and visible in the output.
        // Every score here is inside the cap, so a clamp would change nothing;
        // `tanh` still moves all four, and moves the far pair much further than
        // the near pair. A backend that implemented the cap as a clamp would
        // pass a maximum check and fail this.
        let scores: [Float] = [2, 1, -1, -2]
        let cap: Float = 8
        var output = MutableTensor(dataType: .float32, shape: try TensorShape([4, 1]))
        try ReferenceBackend()
            .softmax(
                try SoftmaxRequest(
                    input: try TensorFixtures.float32(scores, shape: [4, 1]), softcap: cap),
                into: &output)
        let observed = try output.toFloat32Array()

        var uncapped = MutableTensor(dataType: .float32, shape: try TensorShape([4, 1]))
        try ReferenceBackend()
            .softmax(
                try SoftmaxRequest(input: try TensorFixtures.float32(scores, shape: [4, 1])),
                into: &uncapped)
        let plain = try uncapped.toFloat32Array()

        // Flatter, everywhere: the largest weight falls and the smallest rises,
        // which is what a squash on the log-odds does and what a clamp of an
        // in-range row cannot do.
        #expect(observed[0] < plain[0])
        #expect(observed[3] > plain[3])
        #expect(abs(observed[0] - plain[0]) > 1e-3, "the cap changed nothing measurable")
    }

    @Test func `a cap of zero is no cap rather than a row of NaNs`() throws {
        // `0 · tanh(x / 0)` is a NaN, and a header that states zero means the
        // model does not cap. Read literally it would poison every score in the
        // model, which is the one failure in this area that is *not* silent —
        // and is still worth refusing to produce.
        let request = try SoftmaxRequest(
            input: try TensorFixtures.float32([1, 2, 3], shape: [3, 1]), softcap: 0)
        #expect(request.softcap == nil)
        var output = MutableTensor(dataType: .float32, shape: try TensorShape([3, 1]))
        try ReferenceBackend().softmax(request, into: &output)
        #expect(try output.toFloat32Array().allSatisfy { $0.isFinite })
    }

    @Test func `masked positions stay zero under a cap`() throws {
        // The cap must not resurrect the future. `cap · tanh` of a masked score
        // is a perfectly ordinary finite number, so an implementation that
        // capped the whole row and then masked, or that lost the bound while
        // adding the term, would leak the next token into the current one — the
        // failure that turns a prefill into a model that has read its own
        // answer.
        let request = try SoftmaxRequest(
            input: try TensorFixtures.float32(
                [3, 9, 4, 1, 2, 8, 7, 5, 6], shape: [3, 3]), scale: 0.7, softcap: 2,
            causalOffset: 0)
        var output = MutableTensor(dataType: .float32, shape: try TensorShape([3, 3]))
        try ReferenceBackend().softmax(request, into: &output)
        let observed = try output.toFloat32Array()
        #expect(observed[1] == 0 && observed[2] == 0, "row 0 saw a position after it")
        #expect(observed[5] == 0, "row 1 saw a position after it")
        for row in 0 ..< 3 {
            let total = (0 ... row).reduce(Float(0)) { $0 + observed[row * 3 + $1] }
            #expect(Tolerance.agree(total, 1, relative: 1e-5), "row \(row) sums to \(total)")
        }
    }

    // MARK: - The block

    @Test func `the block hands its cap to the softmax that weights the values`() throws {
        // The same wiring `QueryKeyNormalisationTests` uses to make a softmax
        // readable: queries and keys from one weight matrix, so the cache's
        // keys are also the raw queries; an identity output projection and a
        // dead feed-forward, so the second row of the output is
        // `h + p·v₀ + (1 - p)·v₁` per head; and both tokens at position zero, so
        // the rotation is the identity and every score the softmax was handed is
        // computable here.
        var sut = HandBuiltModel(
            width: width, heads: heads, keyValueHeads: heads, headDimension: headDimension,
            feedForward: width)
        sut.addBlock(0, seed: 501)
        let keyWeights = try #require(sut.tensors.first { $0.name == "blk.0.attn_k.weight" })
        // Amplified, and that is a statement about what is being measured. The
        // cap acts on the *gap* between two scores, and at the fixture's natural
        // magnitudes that gap is a few hundredths — where `tanh` is very nearly
        // the identity and a broken implementation would agree with a correct
        // one. Scores several units apart are where the two answers separate,
        // and they are also the magnitudes a real checkpoint produces: Gemma 2
        // caps at 50 because its scores reach it.
        let amplified = keyWeights.values.map { $0 * 3 }
        sut.set("blk.0.attn_k.weight", shape: keyWeights.shape, values: amplified)
        sut.set("blk.0.attn_q.weight", shape: keyWeights.shape, values: amplified)
        sut.set(
            "blk.0.attn_output.weight", shape: [width, width],
            values: HandBuiltModel.identity(width))
        sut.set(
            "blk.0.ffn_down.weight", shape: [width, width],
            values: [Float](repeating: 0, count: width * width))

        let cap: Float = 3
        let plain = try sut.build()
        let capped = try sut.build(metadata: [("attn_logit_softcapping", .float(Double(cap)))])
        #expect(try ArchitectureSupport(of: capped).attentionLogitSoftcap == cap)

        let hidden = TensorFixtures.values(count: width * 2, seed: 51, scale: 0.9)
        let before = try run(plain, hidden: hidden)
        let after = try run(capped, hidden: hidden)

        let scale = 1 / Float(headDimension).squareRoot()
        for head in 0 ..< heads {
            let raw = try keys(of: after.cache, head: head)
            let plane = try values(of: after.cache, head: head)
            var first: Float = 0
            var second: Float = 0
            for element in 0 ..< headDimension {
                first += raw[headDimension + element] * raw[element]
                second += raw[headDimension + element] * raw[headDimension + element]
            }
            // A two-way softmax is a sigmoid of the difference, so the weight is
            // written from the two capped scores rather than from their gap —
            // which is the point: `tanh` is not additive, so `squash(a) -
            // squash(b)` is not `squash(a - b)` and only one of them is the
            // model.
            let weight =
                1
                / (1
                    + Foundation.expf(
                        squash(second * scale, cap: cap) - squash(first * scale, cap: cap)))
            let uncapped = 1 / (1 + Foundation.expf(scale * (second - first)))
            #expect(
                abs(weight - uncapped) > 0.01,
                "head \(head): the fixture's scores were too close for the cap to matter")

            for element in 0 ..< headDimension {
                let index = width + head * headDimension + element
                let expected =
                    hidden[index] + weight * plane[element * 2]
                    + (1 - weight) * plane[element * 2 + 1]
                #expect(
                    Tolerance.agree(after.output[index], expected, relative: 1e-4),
                    "head \(head) element \(element) is \(after.output[index]), not \(expected)")
                #expect(
                    !Tolerance.agree(after.output[index], before.output[index], relative: 1e-5),
                    "head \(head) element \(element): the cap made no difference")
            }
        }
    }

    @Test func `every block carries the cap, not only the first`() throws {
        // A term resolved once for the whole model and copied into each block is
        // the shape of this mistake: block zero would apply it, the rest would
        // not, and the model would run. Asked of each block's *output* rather
        // than of the field it was copied into, because a field that is set and
        // never read is the same failure wearing a passing test.
        var sut = HandBuiltModel(
            width: width, heads: heads, keyValueHeads: heads, headDimension: headDimension,
            feedForward: width, layers: 3)
        for index in 0 ..< 3 { sut.addBlock(index, seed: 600 &+ UInt64(index)) }
        let plain = try sut.build()
        let capped = try sut.build(metadata: [("attn_logit_softcapping", .float(1))])

        let hidden = TensorFixtures.values(count: width * 3, seed: 61, scale: 0.9)
        for index in 0 ..< 3 {
            let before = try run(plain, hidden: hidden, layer: index, tokens: 3)
            let after = try run(capped, hidden: hidden, layer: index, tokens: 3)
            #expect(
                zip(before.output, after.output)
                    .contains {
                        !Tolerance.agree($0, $1, relative: 1e-5)
                    },
                "block \(index) produced the same output capped and uncapped")
        }
    }

    @Test func `a checkpoint that caps its scores still runs, through the path that carries it`()
        throws
    {
        // The compiled region fuses the score, the mask, the softmax and the
        // weighted sum into one node whose only word about what happens before
        // the exponential is its scale, so it is refused for a capped checkpoint
        // — see `DecodeGraphTests`. What must survive that refusal is the model:
        // the region is an optimisation and the cap is the checkpoint.
        var sut = HandBuiltModel(
            width: width, heads: heads, keyValueHeads: heads, headDimension: headDimension,
            feedForward: width)
        sut.addBlock(0, seed: 701)
        sut.set(
            "token_embd.weight", shape: [width, 32],
            values: TensorFixtures.values(count: width * 32, seed: 71, scale: 0.5))
        sut.set("output_norm.weight", shape: [width], values: [Float](repeating: 1, count: width))
        sut.set(
            "output.weight", shape: [width, 32],
            values: TensorFixtures.values(count: width * 32, seed: 72, scale: 0.5))
        let weights = try sut.build(metadata: [("attn_logit_softcapping", .float(4))])
        let model = try LanguageModel(weights: weights, dispatcher: dispatcher())

        let cache = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: weights.architecture, capacity: 4, budgetBytes: 1 << 20))
        let logits = try model.logitsOfLastPosition(
            tokens: [1, 2, 3], positions: [0, 1, 2], cache: cache)
        #expect(logits.count == 32)
        #expect(logits.allSatisfy { $0.isFinite })

        let plainModel = try LanguageModel(weights: try sut.build(), dispatcher: dispatcher())
        let plainCache = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: weights.architecture, capacity: 4, budgetBytes: 1 << 20))
        let plain = try plainModel.logitsOfLastPosition(
            tokens: [1, 2, 3], positions: [0, 1, 2], cache: plainCache)
        #expect(
            zip(logits, plain).contains { !Tolerance.agree($0, $1, relative: 1e-5) },
            "the whole model produced the same logits capped and uncapped")
    }

    // MARK: - Helpers

    private func run(
        _ weights: ModelWeights, hidden: [Float], layer: Int = 0, tokens: Int = 2
    ) throws -> (output: [Float], cache: InMemoryKeyValueCache) {
        let store = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: weights.architecture, capacity: tokens, storage: .none(.float32),
                budgetBytes: 1 << 20))
        let output = try TransformerLayer(layer: layer, of: weights, dispatcher: dispatcher())
            .forward(
                hidden: try TensorFixtures.float32(hidden, shape: [width, tokens]),
                positions: tokens == 2 ? [0, 0] : Array(0 ..< tokens), cache: store
            )
            .toFloat32Array()
        return (output, store)
    }

    /// One head's cached keys, two rows of `headDimension`.
    private func keys(of store: InMemoryKeyValueCache, head: Int) throws -> [Float] {
        var destination = MutableTensor(
            dataType: .float32, shape: try TensorShape([headDimension, 2]))
        try store.read(.keys, layer: 0, head: head, into: &destination)
        return try destination.toFloat32Array()
    }

    /// One head's cached values, `headDimension` rows of two.
    private func values(of store: InMemoryKeyValueCache, head: Int) throws -> [Float] {
        var destination = MutableTensor(
            dataType: .float32, shape: try TensorShape([2, headDimension]))
        try store.read(.values, layer: 0, head: head, into: &destination)
        return try destination.toFloat32Array()
    }
}
