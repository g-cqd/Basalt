import BasaltBackends
import BasaltCore
import BasaltFormats
import Foundation
import Testing

@testable import BasaltMetal

/// Differential verification of `EmbeddingModel`:
/// 1. Bidirectional vs causal self-attention sensitivity (`row 0` depends on future tokens iff `isBidirectional == true`),
/// 2. Compiled Metal `FlashAttention` + split-attention bidirectional & causal parity against `ReferenceBackend`,
/// 3. `.cls`, `.mean`, `.lastToken` (`Qwen3-Embedding`), and `.weightedMean` pooling + Matryoshka truncation + L2 norm,
/// 4. Real `Qwen3-0.6B-Q8_0.gguf` checkpoint embedding across semantic vs unrelated token sequences.
@Suite("EmbeddingModel differential verification")
struct EmbeddingModelTests {
    @Test
    func `bidirectional encoder attention sees future tokens while causal last-token does not`()
        async throws
    {
        var fixture = GraphFixtures(
            width: 64, heads: 4, keyValueHeads: 2, headDimension: 16, feedForward: 128,
            layers: 2, pairing: .halved)
        fixture.fill(attentionBiases: false)
        let weights = try fixture.build()
        let dispatcher = BackendDispatcher(backends: [ReferenceBackend()])

        // `[CLS]` pooling (`row 0`):
        // Under CAUSAL attention (`isBidirectional: false`), `row 0` sees ONLY token 0 — changing tokens `1..<8`
        // MUST leave `row 0` identical!
        // Under BIDIRECTIONAL attention (`isBidirectional: true`), `row 0` attends to ALL tokens `0..<8` —
        // changing tokens `1..<8` MUST move `row 0`!
        let causalCLS = try EmbeddingModel(
            weights: weights, dispatcher: dispatcher,
            configuration: EmbeddingConfiguration(
                isBidirectional: false, pooling: .cls, l2Normalise: false))
        let biCLS = try EmbeddingModel(
            weights: weights, dispatcher: dispatcher,
            configuration: EmbeddingConfiguration(
                isBidirectional: true, pooling: .cls, l2Normalise: false))

        let shape = try KeyValueCacheShape(
            architecture: fixture.architecture, capacity: 32, storage: .none(.float32),
            eviction: .refuse, budgetBytes: 1 << 20)
        let cache = try InMemoryKeyValueCache(shape: shape)

        let seqA = [1, 2, 3, 4, 5, 6, 7, 8]
        let seqB = [1, 11, 13, 15, 17, 19, 21, 23]

        let cA = try causalCLS.embed(tokens: seqA, cache: cache)
        let cB = try causalCLS.embed(tokens: seqB, cache: cache)
        #expect(cA == cB, "causal row 0 leaked future tokens!")

        let bA = try biCLS.embed(tokens: seqA, cache: cache)
        let bB = try biCLS.embed(tokens: seqB, cache: cache)
        let diff = zip(bA, bB).map { abs($0 - $1) }.max() ?? 0
        #expect(diff > 1e-3, "bidirectional row 0 failed to attend to tokens 1..<8 (max diff=\(diff))")
    }

    @Test(
        arguments: [
            EmbeddingConfiguration(isBidirectional: true, pooling: .mean, matryoshkaDimension: 32, l2Normalise: true),
            EmbeddingConfiguration(isBidirectional: true, pooling: .cls, matryoshkaDimension: nil, l2Normalise: true),
            EmbeddingConfiguration(
                isBidirectional: false, pooling: .lastToken, matryoshkaDimension: 48, l2Normalise: true),
            EmbeddingConfiguration(
                isBidirectional: true, pooling: .weightedMean, matryoshkaDimension: nil, l2Normalise: false)
        ])
    func `compiled Metal EmbeddingModel matches ReferenceBackend across Flash and Split widths`(
        config: EmbeddingConfiguration
    ) async throws {
        guard let metal = MetalFixtures.backend() else { return }
        var fixture = GraphFixtures(
            width: 64, heads: 4, keyValueHeads: 2, headDimension: 16, feedForward: 128,
            layers: 2, pairing: .halved)
        fixture.fill(attentionBiases: false)
        let weights = try fixture.build()

        let hostModel = try EmbeddingModel(
            weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend()]),
            configuration: config)
        let gpuBase = try EmbeddingModel(
            weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend(), metal]),
            configuration: config)

        let shape = try KeyValueCacheShape(
            architecture: fixture.architecture, capacity: 128, storage: .none(.float32),
            eviction: .refuse, budgetBytes: 1 << 22)
        let hostCache = try InMemoryKeyValueCache(shape: shape)
        let gpuCache = try MetalKeyValueCache(shape: shape, on: metal)

        // Test `T = 1` (`attention_split`) and `T = 37` (`attention_flash`, crosses 32-key Flash tile!)
        let prepared = await gpuBase.preparingLengths([1, 37], over: gpuCache)
        #expect(prepared.declined.isEmpty, "declined: \(prepared.declined.joined(separator: "; "))")

        for length in [1, 37] {
            let tokens = (0 ..< length).map { ($0 * 7 + 3) % fixture.architecture.vocabularySize }
            let want = try hostModel.embed(tokens: tokens, cache: hostCache)
            let got = try prepared.model.embed(tokens: tokens, cache: gpuCache)
            #expect(got.count == (config.matryoshkaDimension ?? 64))
            if config.l2Normalise {
                let normSq = got.reduce(0.0) { $0 + Double($1) * Double($1) }
                #expect(abs(normSq - 1.0) < 1e-5, "unit norm violated: \(normSq)")
            }
            let cos = EmbeddingModel.cosineSimilarity(got, want)
            #expect(cos > 0.999_99, "cosine similarity \(cos) at T=\(length) for \(config)")
            let err = HybridKernelHarness.worstRelativeError(got, want)
            #expect(err < 2e-5, "embedding relative error \(err) at T=\(length)")
        }
    }

    @Test
    func `real Qwen3-0.6B-Q8_0 checkpoint embeds sequences identically on Metal and Reference`()
        async throws
    {
        let path = "/tmp/basalt-models/Qwen3-0.6B-Q8_0.gguf"
        guard FileManager.default.fileExists(atPath: path),
            let metal = MetalFixtures.backend()
        else { return }
        let weights = try GGUFFormat.load(at: URL(fileURLWithPath: path))
        let config = EmbeddingConfiguration.causalLastToken(matryoshkaDimension: 256)

        // Use 4 layers so ReferenceBackend oracle finishes in milliseconds while exercising real Q8_0 Qwen3!
        let hostModel = try EmbeddingModel(
            weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend()]),
            configuration: config, layerCount: 4)
        let gpuBase = try EmbeddingModel(
            weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend(), metal]),
            configuration: config, layerCount: 4)

        let shape = try KeyValueCacheShape(
            architecture: weights.architecture, capacity: 64, storage: .none(.float16),
            eviction: .refuse, budgetBytes: 1 << 26)
        let hostCache = try InMemoryKeyValueCache(shape: shape)
        let gpuCache = try MetalKeyValueCache(shape: shape, on: metal)

        let prepared = await gpuBase.preparingLengths([12], over: gpuCache)
        #expect(
            prepared.declined.isEmpty,
            "Qwen3 embedding compile declined: \(prepared.declined.joined(separator: "; "))")

        let seq1 = [151_644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 151_645, 198]
        let seq2 = [151_644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 0, 151_645, 198]
        let want1 = try hostModel.embed(tokens: seq1, cache: hostCache)
        let got1 = try prepared.model.embed(tokens: seq1, cache: gpuCache)
        let got2 = try prepared.model.embed(tokens: seq2, cache: gpuCache)

        #expect(got1.count == 256)
        let oracleCos = EmbeddingModel.cosineSimilarity(got1, want1)
        #expect(oracleCos > 0.999_9, "Qwen3-0.6B Metal vs Reference cosine=\(oracleCos)")
        let nearCos = EmbeddingModel.cosineSimilarity(got1, got2)
        #expect(nearCos > 0.85 && nearCos < 0.999_99, "near-duplicate prompts cosine=\(nearCos)")
    }
}
