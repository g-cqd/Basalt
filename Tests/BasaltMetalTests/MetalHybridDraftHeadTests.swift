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

    /// The head's tensors and its one block, beside the trunk.
    struct Head {
        let block: TransformerLayer
        let projection: TensorView
        let embeddingNorm: TensorView
        let hiddenNorm: TensorView
        let outputNorm: TensorView
        let blockIndex: Int
    }

    private func vector(_ values: [Float]) throws -> MutableTensor {
        var tensor = MutableTensor(dataType: .float32, shape: try TensorShape([values.count, 1]))
        tensor.withMutableSpan(of: Float.self) { span in
            for index in values.indices { span[index] = values[index] }
        }
        return tensor
    }

    private func normalise(
        _ input: MutableTensor, _ gain: TensorView, epsilon: Float, _ dispatcher: BackendDispatcher
    ) throws -> MutableTensor {
        let request = try NormalisationRequest(input: try input.view(), gain: gain, epsilon: epsilon)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        try dispatcher.backend(for: request.descriptor).rmsNorm(request, into: &output)
        return output
    }

    private func project(
        _ input: MutableTensor, _ weights: TensorView, _ dispatcher: BackendDispatcher
    ) throws -> MutableTensor {
        let request = try MatrixMultiplyRequest(input: try input.view(), weights: weights)
        var output = MutableTensor(dataType: .float32, shape: request.outputShape)
        try dispatcher.backend(for: request.descriptor).matrixMultiply(request, into: &output)
        return output
    }

    /// Acceptance of the head's proposals over a prompt and a greedy continuation of it.
    private func acceptance(
        _ name: String, hidden: Hidden, tokens: Int, hiddenFirst: Bool = false, offset: Int = 1
    ) async throws -> (accepted: Int, proposed: Int)? {
        let url = MetalFixtures.models.appendingPathComponent(name)
        try MetalFixtures.requireCheckpoint(url)
        guard let backend = MetalFixtures.backend() else { return nil }
        let weights = try ModelLoader(formats: [GGUFFormat.self]).load(at: url)
        let architecture = weights.architecture
        let dispatcher = BackendDispatcher(backends: [ReferenceBackend(), backend])
        let model = try LanguageModel(weights: weights, dispatcher: dispatcher)
        let support = model.support
        let trunk = try (0 ..< architecture.layerCount)
            .map { (index) throws(EngineError) in
                try TransformerLayer(layer: index, of: weights, dispatcher: dispatcher, support: support)
            }
        let headIndex = architecture.layerCount
        let prefix = "blk.\(headIndex).nextn."
        let head = Head(
            block: try TransformerLayer(
                layer: headIndex, of: weights, dispatcher: dispatcher, support: support),
            projection: try weights.view(of: prefix + "eh_proj.weight"),
            embeddingNorm: try weights.view(of: prefix + "enorm.weight"),
            hiddenNorm: try weights.view(of: prefix + "hnorm.weight"),
            outputNorm: try weights.view(of: prefix + "shared_head_norm.weight"),
            blockIndex: headIndex)
        let trunkCache = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: architecture, capacity: 160, storage: .none(.float32), budgetBytes: 1 << 30))
        let slot = try #require(architecture.attentionSlot(ofLayer: headIndex))
        let headCache = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                layerCount: slot + 1, keyValueHeadCount: architecture.keyValueHeadCount,
                headDimension: architecture.headDimension, capacity: 160, storage: .none(.float32),
                budgetBytes: 1 << 30))

        let width = architecture.embeddingDimension
        let table = try weights.view(of: model.embeddingName)
        let outputNorm = try weights.view(of: model.outputNormName)
        func embed(_ token: Int) throws -> MutableTensor {
            var hidden = MutableTensor(dataType: .float32, shape: try TensorShape([width, 1]))
            var row = MutableTensor(dataType: .float32, shape: try TensorShape([width]))
            try LanguageModel.gather(
                token: token, from: table, scale: support.embeddingScale, index: 0, into: &hidden, row: &row)
            return hidden
        }
        func argmax(_ logits: MutableTensor) throws -> Int {
            SamplingPolicy.argmax(try logits.toFloat32Array())
        }

        var sequence = MetalHybridCheckpointTests.prompt
        let promptLength = sequence.count
        var trunkHidden: [MutableTensor] = []
        var position = 0
        while position < promptLength + tokens - 1 {
            var state = try embed(sequence[position])
            for layer in trunk {
                state = try layer.forward(
                    hidden: try state.view(), positions: [position], cache: trunkCache)
            }
            trunkCache.recurrentState?.advance(by: 1)
            let normed = try normalise(state, outputNorm, epsilon: architecture.normEpsilon, dispatcher)
            trunkHidden.append(hidden == .normalised ? normed : state)
            let next = try argmax(try model.project(try normed.view(), scratch: nil))
            if position + 1 >= sequence.count { sequence.append(next) }
            position += 1
        }

        var accepted = 0
        var proposed = 0
        for position in 0 ..< (sequence.count - 2) {
            let embedded = try normalise(
                try embed(sequence[position + 1]), head.embeddingNorm, epsilon: architecture.normEpsilon,
                dispatcher)
            let carried = try normalise(
                trunkHidden[position], head.hiddenNorm, epsilon: architecture.normEpsilon, dispatcher)
            let joined = try vector(
                hiddenFirst
                    ? try carried.toFloat32Array() + embedded.toFloat32Array()
                    : try embedded.toFloat32Array() + carried.toFloat32Array())
            var state = try project(joined, head.projection, dispatcher)
            state = try head.block.forward(
                hidden: try state.view(), positions: [position + offset], cache: headCache)
            let normed = try normalise(state, head.outputNorm, epsilon: architecture.normEpsilon, dispatcher)
            let draft = try argmax(try model.project(try normed.view(), scratch: nil))
            proposed += 1
            if draft == sequence[position + 2] { accepted += 1 }
        }
        return (accepted, proposed)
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
