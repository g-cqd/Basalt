import BasaltBackends
import BasaltCore
import Foundation
import Testing

/// The two terms that sit outside every block: a scale on the way in and a cap
/// on the way out.
///
/// Both were refused rather than run, and both are one line. What makes them
/// worth a suite of their own is that neither is *visible*: a checkpoint missing
/// its embedding scale produces a residual stream a factor of fifty small, which
/// the first normalisation in the first block removes entirely — so the block
/// outputs are almost right, the text is fluent, and only the relative weight of
/// the residual against what attention adds to it has quietly changed. A
/// checkpoint missing its softcap produces logits that are simply larger, which
/// changes nothing about the argmax and everything about the sampled
/// distribution.
///
/// So neither can be tested by "it runs". Each is tested against an independent
/// oracle: the same model with the term folded into its weights by hand.
@Suite("Gemma's head and tail")
struct GemmaHeadAndTailTests {
    private let width = 8
    private let vocabulary = 32

    private func dispatcher() -> BackendDispatcher {
        BackendDispatcher(backends: [ReferenceBackend()])
    }

    /// A whole model — a block, an embedding table, a final norm and a head.
    ///
    /// The embedding table is an argument rather than a constant because the
    /// oracle for the scale is *the same model with the table pre-multiplied*,
    /// and that is only a fair oracle if nothing else about the two differs.
    private func model(
        architecture: String, embeddings: [Float],
        metadata: [(String, MetadataValue)] = []
    ) throws -> LanguageModel {
        var built = HandBuiltModel(
            width: width, heads: 1, keyValueHeads: 1, headDimension: width, feedForward: width,
            architecture: architecture)
        built.addBlock(0, seed: 909)
        built.set("token_embd.weight", shape: [width, vocabulary], values: embeddings)
        built.set(
            "output_norm.weight", shape: [width],
            values: [Float](repeating: 1, count: width))
        built.set(
            "output.weight", shape: [width, vocabulary],
            values: TensorFixtures.values(count: width * vocabulary, seed: 77, scale: 0.5))
        return try LanguageModel(
            weights: try built.build(metadata: metadata), dispatcher: dispatcher())
    }

    private func logits(_ model: LanguageModel, tokens: [Int]) throws -> [Float] {
        let cache = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: model.architecture, capacity: 16, budgetBytes: 1 << 20))
        return try model.logitsOfLastPosition(
            tokens: tokens, positions: Array(0 ..< tokens.count), cache: cache)
    }

    // MARK: - The scale on the way in

    @Test func `a gemma multiplies its embeddings by the square root of their width`() throws {
        // The oracle is a llama whose embedding table already carries the
        // factor. If the scale is applied where Gemma applies it — once, to the
        // gathered rows, before the first block — then the two models are the
        // same function and their logits agree to rounding. Nothing else in
        // either model differs, so an agreement here cannot come from anywhere
        // but the scale.
        let table = TensorFixtures.values(count: width * vocabulary, seed: 31, scale: 0.5)
        let factor = Float(width).squareRoot()

        let gemma = try logits(try model(architecture: "gemma3", embeddings: table), tokens: [1, 4])
        let folded = try logits(
            try model(architecture: "llama", embeddings: table.map { $0 * factor }), tokens: [1, 4])
        let unscaled = try logits(
            try model(architecture: "llama", embeddings: table), tokens: [1, 4])

        for index in 0 ..< vocabulary {
            #expect(
                Tolerance.agree(gemma[index], folded[index], relative: 1e-4),
                "logit \(index): gemma \(gemma[index]) against pre-scaled \(folded[index])")
        }
        // The control: without the term the answer is different, so the
        // agreement above is not the agreement of two identical computations.
        #expect(zip(gemma, unscaled).contains { !Tolerance.agree($0, $1, relative: 1e-4) })
    }

    @Test func `a llama's embeddings are not scaled`() throws {
        // The other half. A scale applied to every family would be just as
        // silent and just as wrong, and would pass the test above.
        let table = TensorFixtures.values(count: width * vocabulary, seed: 31, scale: 0.5)
        let plain = try logits(try model(architecture: "llama", embeddings: table), tokens: [1, 4])
        let folded = try logits(
            try model(
                architecture: "llama", embeddings: table.map { $0 * Float(width).squareRoot() }),
            tokens: [1, 4])
        #expect(zip(plain, folded).contains { !Tolerance.agree($0, $1, relative: 1e-4) })
    }

    // MARK: - The cap on the way out

    @Test func `final softcapping squashes every logit through a tanh`() throws {
        // `cap · tanh(x / cap)` is not a clamp: it moves *every* logit, not just
        // the large ones, and it moves them by different amounts. So the check
        // is the identity itself at every position, not a bound on the maximum
        // — a decoder that clipped instead would satisfy a bound and change the
        // distribution.
        let table = TensorFixtures.values(count: width * vocabulary, seed: 31, scale: 0.5)
        let cap: Float = 3
        let raw = try logits(try model(architecture: "llama", embeddings: table), tokens: [2, 5])
        let capped = try logits(
            try model(
                architecture: "llama", embeddings: table,
                metadata: [("final_logit_softcapping", .float(Double(cap)))]),
            tokens: [2, 5])

        for index in 0 ..< vocabulary {
            let expected = cap * tanh(raw[index] * (1 / cap))
            #expect(
                Tolerance.agree(capped[index], expected, relative: 1e-5),
                "logit \(index): \(capped[index]) against \(expected)")
        }
        // A cap that changed nothing would pass the identity trivially at these
        // magnitudes only if tanh were the identity, which it is not — but say
        // so anyway, because the fixture's logits could have been small.
        #expect(zip(raw, capped).contains { !Tolerance.agree($0, $1, relative: 1e-3) })
    }

    @Test func `the ordering a greedy decoder sees survives the cap`() throws {
        // Worth pinning separately: `cap · tanh(x / cap)` is strictly
        // increasing, so softcapping cannot change an argmax. That is what
        // makes it invisible to every greedy test in this package and why it
        // needed a test that looks at the values.
        let table = TensorFixtures.values(count: width * vocabulary, seed: 31, scale: 0.5)
        let raw = try logits(try model(architecture: "llama", embeddings: table), tokens: [2, 5])
        let capped = try logits(
            try model(
                architecture: "llama", embeddings: table,
                metadata: [("final_logit_softcapping", .float(30))]),
            tokens: [2, 5])
        let rawOrder = raw.enumerated().sorted { $0.element > $1.element }.map(\.offset)
        let cappedOrder = capped.enumerated().sorted { $0.element > $1.element }.map(\.offset)
        #expect(rawOrder == cappedOrder)
    }
}
