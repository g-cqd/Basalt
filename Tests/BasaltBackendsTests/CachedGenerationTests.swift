import BasaltCore
import BasaltFormats
import Foundation
import Testing

@testable import BasaltBackends

/// A key/value cache is only worth having if attending over it gives the same
/// answer as attending over the tokens themselves. Everything else here — the
/// eviction policy, the wall a bounded cache reports, the shape check — is about
/// what happens at the edges of that guarantee.
@Suite("Cached generation")
struct CachedGenerationTests {
    private func dispatcher() -> BackendDispatcher {
        let (sut, _) = BackendDispatcher.discovering([ReferenceBackend.self, SMEBackend.self])
        return sut
    }

    private func model() throws -> ModelWeights {
        try ModelLoader(formats: [GGUFFormat.self, MLXFormat.self])
            .load(at: try ModelFixtures.require(ModelFixtures.gguf("Q8_0"), "download"))
    }

    private func cache(
        for architecture: ArchitectureMetadata, capacity: Int,
        eviction: KeyValueCacheEviction = .refuse
    ) throws -> InMemoryKeyValueCache {
        try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: architecture, capacity: capacity, eviction: eviction,
                budgetBytes: 1 << 30))
    }

    @Test func `decoding one token at a time gives what prefilling them together gave`() throws {
        // The property the whole design rests on. A cache is a claim that the
        // work already done need not be redone, and the claim is only true if
        // the last row of a batched forward equals a single-token forward over a
        // cache that already holds the rows before it. A rotary embedding
        // applied at the wrong index, a causal offset off by one, a head mapped
        // to the wrong plane, or a ring read starting at the wrong slot all
        // break exactly this and nothing else.
        let weights = try model()
        let sut = try TransformerLayer(layer: 0, of: weights, dispatcher: dispatcher())
        let architecture = weights.architecture
        let width = architecture.embeddingDimension
        let tokens = 4
        let values = TensorFixtures.values(count: width * tokens, seed: 11, scale: 0.5)

        let batched =
            try sut.forward(
                hidden: try TensorFixtures.float32(values, shape: [width, tokens]),
                positions: Array(0 ..< tokens),
                cache: try cache(for: architecture, capacity: tokens)
            )
            .toFloat32Array()

        // The same tokens, one at a time, through a cache that starts empty.
        let incremental = try cache(for: architecture, capacity: tokens)
        var last: [Float] = []
        for token in 0 ..< tokens {
            let row = Array(values[(token * width) ..< ((token + 1) * width)])
            last =
                try sut.forward(
                    hidden: try TensorFixtures.float32(row, shape: [width, 1]),
                    positions: [token], cache: incremental
                )
                .toFloat32Array()
            #expect(incremental.length(ofLayer: 0) == token + 1)
        }

        let expected = Array(batched[((tokens - 1) * width) ..< (tokens * width)])
        #expect(last.count == expected.count)
        // Non-vacuity: the rows of a batched forward differ from each other, so
        // agreeing with the right one is a claim and not an accident.
        let firstRow = Array(batched[0 ..< width])
        #expect(
            zip(firstRow, expected)
                .contains {
                    !Tolerance.agree($0, $1, relative: 1e-3)
                }, "the batched rows are indistinguishable, so the comparison proves nothing")
        // Both paths read the same fp16 cache and accumulate in the same order,
        // so the only permitted difference is fp32 rounding across a reduction
        // of `width` terms.
        let tolerance = Tolerance.float32DotProduct(terms: width)
        for index in 0 ..< expected.count {
            #expect(
                Tolerance.agree(last[index], expected[index], relative: tolerance),
                "position \(index): incremental \(last[index]) against batched \(expected[index])")
        }
    }

    @Test func `the first row of a prefill is what that token alone gives`() throws {
        // The check that pins the *orientation* the cache is read in, which the
        // test above cannot: comparing two runs of the same code proves they
        // agree with each other, not that either is right.
        //
        // Causal masking means row 0 attends to position 0 and nothing else, so
        // a four-token prefill's first row must equal a one-token forward. The
        // reduction over one position is arithmetically trivial and independent
        // of layout; the reduction over four is neither. A value plane read
        // element-major where it is stored position-major, or the reverse,
        // agrees with itself at length one and disagrees here.
        let weights = try model()
        let sut = try TransformerLayer(layer: 0, of: weights, dispatcher: dispatcher())
        let architecture = weights.architecture
        let width = architecture.embeddingDimension
        let tokens = 4
        let values = TensorFixtures.values(count: width * tokens, seed: 12, scale: 0.5)

        let batched =
            try sut.forward(
                hidden: try TensorFixtures.float32(values, shape: [width, tokens]),
                positions: Array(0 ..< tokens),
                cache: try cache(for: architecture, capacity: tokens)
            )
            .toFloat32Array()
        let alone =
            try sut.forward(
                hidden: try TensorFixtures.float32(Array(values[0 ..< width]), shape: [width, 1]),
                positions: [0], cache: try cache(for: architecture, capacity: 1)
            )
            .toFloat32Array()

        let tolerance = Tolerance.float32DotProduct(terms: width)
        for index in 0 ..< width {
            #expect(
                Tolerance.agree(alone[index], batched[index], relative: tolerance),
                "position \(index): alone \(alone[index]) against prefill row 0 \(batched[index])")
        }
    }

    @Test func `a rolling window keeps generating past the capacity it was built for`() throws {
        // An unbounded chat exceeds any preallocation, so the policy has to be
        // survivable rather than merely reportable: the block keeps producing
        // finite output, the length pins at the capacity, and the cache says
        // how much it forgot.
        let weights = try model()
        let sut = try TransformerLayer(layer: 0, of: weights, dispatcher: dispatcher())
        let architecture = weights.architecture
        let width = architecture.embeddingDimension
        let store = try cache(for: architecture, capacity: 3, eviction: .slidingWindow)

        for token in 0 ..< 7 {
            let row = TensorFixtures.values(count: width, seed: UInt64(token) + 20, scale: 0.5)
            let output = try sut.forward(
                hidden: try TensorFixtures.float32(row, shape: [width, 1]),
                positions: [token], cache: store)
            #expect(try output.toFloat32Array().allSatisfy(\.isFinite))
        }
        #expect(store.length(ofLayer: 0) == 3)
        #expect(store.evictedCount(ofLayer: 0) == 4)
        // Bounded means bounded: the read cost stops growing when the window
        // does, which is the whole reason to accept forgetting.
        #expect(store.bytesReadPerToken == store.shape.bytesRead(length: 3))
    }

    @Test func `a bounded cache reports the wall instead of forgetting silently`() throws {
        let weights = try model()
        let sut = try TransformerLayer(layer: 0, of: weights, dispatcher: dispatcher())
        let architecture = weights.architecture
        let width = architecture.embeddingDimension
        let store = try cache(for: architecture, capacity: 2)

        #expect(throws: EngineError.cacheCapacityExceeded(requested: 3, capacity: 2)) {
            try sut.forward(
                hidden: try TensorFixtures.float32(
                    TensorFixtures.values(count: width * 3, seed: 30, scale: 0.5),
                    shape: [width, 3]),
                positions: [0, 1, 2], cache: store)
        }
        // Nothing was written, so the next attempt starts from where it was.
        #expect(store.length(ofLayer: 0) == 0)
    }

    @Test func `a cache shaped for another model is refused rather than written into`() throws {
        // Two models with the same head width and different head counts would
        // otherwise interleave their keys and produce fluent nonsense.
        let weights = try model()
        let sut = try TransformerLayer(layer: 0, of: weights, dispatcher: dispatcher())
        let architecture = weights.architecture
        let width = architecture.embeddingDimension
        let wrong = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                layerCount: architecture.layerCount,
                keyValueHeadCount: architecture.keyValueHeadCount + 1,
                headDimension: architecture.headDimension,
                capacity: 4, budgetBytes: 1 << 30))

        #expect(
            throws: EngineError.shapeMismatch(
                expected: [
                    architecture.layerCount, architecture.keyValueHeadCount,
                    architecture.headDimension
                ],
                actual: [
                    architecture.layerCount, architecture.keyValueHeadCount + 1,
                    architecture.headDimension
                ])
        ) {
            try sut.forward(
                hidden: try TensorFixtures.float32(
                    TensorFixtures.values(count: width, seed: 40, scale: 0.5), shape: [width, 1]),
                positions: [0], cache: wrong)
        }
    }

    @Test func `the block prices grouped-query attention on key/value heads`() throws {
        // The fixture is a real grouped-query model, so the group factor is not
        // hypothetical: what the block reads per token is the cache's own
        // figure, counted once per key/value head, and not that figure
        // multiplied by the number of query heads that share each plane.
        let architecture = try model().architecture
        #expect(architecture.keyValueHeadCount < architecture.headCount)
        let store = try cache(for: architecture, capacity: 8)
        let shape = store.shape
        #expect(
            shape.bytesReadPerLayer(length: 8)
                == 2 * architecture.keyValueHeadCount * shape.planeByteCount(length: 8))
        // And the descriptor's own shape accounts for exactly one of those
        // planes, so the two terms together are the whole read and no more.
        #expect(
            shape.bytesReadBesideOnePlane(length: 8) + shape.planeByteCount(length: 8)
                == shape.bytesReadPerLayer(length: 8))
    }
}
