import BasaltBackends
import BasaltFormats
import Foundation
import Testing

@testable import BasaltCore
@testable import BasaltMetal

/// What a Qwen3.5 checkpoint's multi-token-prediction head is, established by what it predicts.
///
/// Speculative decoding is lossless by construction, so text equal to plain greedy decoding says nothing about whether a
/// draft head is implemented right. Its **acceptance rate** does: a head computed from the wrong hidden state, with its two
/// halves concatenated the wrong way round or at the wrong position, proposes close to noise. This suite runs the trunk on
/// the host oracle's own blocks, feeds the head the trunk's hidden state at position `p` and the token at `p + 1`, and counts
/// how often the head's greedy token equals the trunk's at `p + 2`.
@Suite("Hybrid draft head", .serialized)
struct MetalHybridDraftHeadTests {
    /// Which hidden state of the trunk the head reads.
    enum Hidden: String, CaseIterable, Sendable {
        /// After the trunk's final normalisation, as vLLM's Qwen3-Next hands it over.
        case normalised
        /// The residual stream before it.
        case residual
    }

    /// Acceptance of the head's proposals over a prompt and a greedy continuation of it. The head's own pieces build the
    /// joined row's two halves and run everything after it; the probe chooses only which state goes in and in which order.
    private func acceptance(
        _ name: String, hidden: Hidden, tokens: Int, hiddenFirst: Bool = false
    ) async throws -> (accepted: Int, proposed: Int)? {
        let url = MetalFixtures.models.appendingPathComponent(name)
        try MetalFixtures.requireCheckpoint(url)
        guard let backend = MetalFixtures.backend() else { return nil }
        let weights = try ModelLoader(formats: [GGUFFormat.self]).load(at: url)
        let architecture = weights.architecture
        let dispatcher = BackendDispatcher(backends: [ReferenceBackend(), backend])
        let model = try LanguageModel(weights: weights, dispatcher: dispatcher)
        let head = try #require(try HybridDraftHead(of: model))
        let trunk = try (0 ..< architecture.layerCount)
            .map { (index) throws(EngineError) in
                try TransformerLayer(layer: index, of: weights, dispatcher: dispatcher, support: model.support)
            }
        let trunkCache = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: architecture, capacity: 160, storage: .none(.float32), budgetBytes: 1 << 30))
        let headCache = try InMemoryKeyValueCache(shape: try head.cacheShape(of: model, capacity: 160))
        let finalGain = try weights.view(of: model.outputNormName).materialisedFloat32()

        var sequence = MetalHybridCheckpointTests.prompt
        var carried: [MutableTensor] = []
        for position in 0 ..< (MetalHybridCheckpointTests.prompt.count + tokens - 1) {
            var state = try HybridDraftHead.column(try HybridDraftHead.embedding(of: sequence[position], model: model))
            for layer in trunk {
                state = try layer.forward(hidden: try state.view(), positions: [position], cache: trunkCache)
            }
            trunkCache.recurrentState?.advance(by: 1)
            let normed = try HybridDraftHead.column(
                HybridDraftHead.normalise(try state.toFloat32Array(), finalGain, architecture.normEpsilon))
            carried.append(hidden == .normalised ? normed : state)
            let next = SamplingPolicy.argmax(try model.project(try normed.view(), scratch: nil).toFloat32Array())
            if position + 1 >= sequence.count { sequence.append(next) }
        }

        var accepted = 0
        for position in 0 ..< (sequence.count - 2) {
            let halves = try head.halves(
                hidden: try carried[position].view(), token: sequence[position + 1], model: model)
            let joined = hiddenFirst ? halves.hidden + halves.embedding : halves.embedding + halves.hidden
            let logits = try head.logits(joined: joined, position: position + 1, model: model, cache: headCache)
            if SamplingPolicy.argmax(logits) == sequence[position + 2] { accepted += 1 }
        }
        return (accepted, sequence.count - 2)
    }

    /// Measured on Qwen3.5-0.8B Q8_0, the first 40 tokens of `prompt-long.txt` then 80 greedy ones: 80 of 118 proposals
    /// accepted reading the normalised hidden state with the embedding first, 53 reading the residual stream, 2 with the
    /// two halves swapped. The bounds sit well inside those gaps, so a head built on the wrong convention fails.
    @Test
    func `the draft head predicts the trunk's token two ahead, and only under its own convention`()
        async throws
    {
        let name = "Qwen3.5-0.8B-Q8_0.gguf"
        guard let right = try await acceptance(name, hidden: .normalised, tokens: 80) else { return }
        guard let swapped = try await acceptance(name, hidden: .normalised, tokens: 80, hiddenFirst: true)
        else { return }
        let rate = Double(right.accepted) / Double(right.proposed)
        let chance = Double(swapped.accepted) / Double(swapped.proposed)
        #expect(rate > 0.5, "\(right.accepted) of \(right.proposed) accepted")
        #expect(chance < 0.1, "the halves swapped still predicted \(swapped.accepted) of \(swapped.proposed)")
    }

    /// The head compiled into one region proposes what the host oracle's per-operation head proposes, position by position,
    /// with logits within the bound the compiled decode step is held to (2e-3 relative, `MetalDecodeGraphTests`).
    @Test
    func `the compiled head proposes what the host head proposes`() async throws {
        let url = MetalFixtures.models.appendingPathComponent("Qwen3.5-0.8B-Q8_0.gguf")
        try MetalFixtures.requireCheckpoint(url)
        guard let backend = MetalFixtures.backend() else { return }
        let weights = try ModelLoader(formats: [GGUFFormat.self]).load(at: url)
        let model = try LanguageModel(
            weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend(), backend]))
        let head = try #require(try HybridDraftHead(of: model))
        let shape = try head.cacheShape(of: model, capacity: 64)
        let device = try MetalKeyValueCache(shape: shape, on: backend)
        let host = try InMemoryKeyValueCache(shape: shape)
        let built = await head.compiled(for: model, over: device)
        let region = try #require(built.head, "\(built.declined ?? "no reason")")
        let width = model.architecture.embeddingDimension
        var worst: Float = 0
        for position in 0 ..< 12 {
            let values = GraphFixtures.values(count: width, seed: UInt64(position) + 100, scale: 2)
            var hidden = MutableTensor(dataType: .float32, shape: try TensorShape([width, 1]))
            hidden.withMutableSpan(of: Float.self) { span in
                for index in values.indices { span[index] = values[index] }
            }
            let token = (position * 977) % model.architecture.vocabularySize
            let expected = try head.logits(
                hidden: try hidden.view(), token: token, position: position, model: model, cache: host)
            let produced = try region.logits(
                hidden: try hidden.view(), token: token, position: position, cache: device)
            for index in expected.indices {
                worst = max(worst, abs(expected[index] - produced[index]) / max(abs(expected[index]), 1))
            }
            #expect(SamplingPolicy.argmax(expected) == SamplingPolicy.argmax(produced), "position \(position)")
        }
        #expect(worst < 2e-3, "worst relative logit difference \(worst)")
    }
}
