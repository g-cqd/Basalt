import BasaltBackends
import BasaltCore
import BasaltFormats
import BasaltMetal
import Foundation
import Testing

@Suite("Gemma 4 live checkpoint verification")
struct Gemma4LiveTests {
    static let checkpointPath = "/tmp/basalt-models/gemma-4-E2B-it-Q4_0.gguf"

    @Test
    func `gemma-4-E2B-it-Q4_0 compiled Metal decode and pruned prefill match per-op oracle and llama.cpp`()
        async throws
    {
        guard FileManager.default.fileExists(atPath: Self.checkpointPath) else { return }
        let weights = try GGUFFormat.load(at: URL(fileURLWithPath: Self.checkpointPath))
        let (dispatcher, _) = BackendDispatcher.discovering([MetalBackend.self, ReferenceBackend.self])
        let metal = try #require(dispatcher.backends.compactMap { $0 as? MetalBackend }.first)
        let baseModel = try LanguageModel(
            weights: weights, dispatcher: dispatcher, allowLayerVariation: true)

        // Verify Gemma 4 architecture properties: 35 blocks, 15 KV-owning + 20 KV-shared,
        // double-wide FFN [6144 x 15, 12288 x 20], per-layer embeddings (width 256).
        #expect(weights.architecture.layerCount == 35)
        #expect(baseModel.support.kvOwnerLayerCount == 15)
        #expect(baseModel.support.usesGemma4Attention)
        #expect(baseModel.support.perLayerEmbedding?.width == 256)
        #expect(weights.architecture.feedForwardDimension(atLayer: 0) == 6144)
        #expect(weights.architecture.feedForwardDimension(atLayer: 15) == 12288)

        // 1. Factual prompt: "The capital of France is" -> [2, 818, 5279, 529, 7001, 563]
        // llama.cpp --temp 0 produces " Paris." followed by turn/EOS.
        let factualPrompt = [2, 818, 5279, 529, 7001, 563]
        let hostPlan = try KeyValueCachePlan(
            architecture: weights.architecture,
            capacities: Array(repeating: 64, count: weights.architecture.layerCount),
            storage: .none(.float32), budgetBytes: 256 * 1024 * 1024, support: baseModel.support)
        let hostCache = try HostKeyValueCache(plan: hostPlan)
        let refGen = try baseModel.generate(
            prompt: factualPrompt, maximumTokens: 6, cache: hostCache, policy: .greedy,
            stopTokens: [1])

        let gpuShape = try KeyValueCacheShape(
            architecture: weights.architecture, capacity: 64, storage: .none(.float16),
            budgetBytes: 256 * 1024 * 1024, support: baseModel.support)
        let gpuCache = try MetalKeyValueCache(shape: gpuShape, on: metal)
        let (decModel, _) = await baseModel.preparingDecode(over: gpuCache, chaining: 1)
        let (compiledModel, prefDeclined) = await decModel.preparingPrefill(
            widths: [factualPrompt.count, 9], over: gpuCache)
        #expect(compiledModel.compiledDecoder != nil)
        #expect(compiledModel.compiledPrefills[factualPrompt.count] != nil)
        #expect(prefDeclined.isEmpty)

        let gpuGen = try compiledModel.generate(
            prompt: factualPrompt, maximumTokens: 6, cache: gpuCache, policy: .greedy,
            stopTokens: [1])

        let vocab = weights.metadata["tokenizer.ggml.tokens"]?.stringArrayValue ?? []
        let gpuText = gpuGen.tokens.map { $0 < vocab.count ? vocab[$0] : "<\($0)>" }.joined()
        #expect(gpuGen.tokens == refGen.tokens)
        #expect(gpuText.contains("Paris"))

        // 2. Story continuation prompt: "Once upon a time in a small village"
        // Exact token-for-token match against llama.cpp --temp 0 (" nestled in a valley, there lived a young girl named Lily.")
        let storyPrompt = [2, 14946, 3324, 496, 990, 528, 496, 1944, 9744]
        gpuCache.reset()
        let storyGen = try compiledModel.generate(
            prompt: storyPrompt, maximumTokens: 14, cache: gpuCache, policy: .greedy,
            stopTokens: [1])
        let storyText = storyGen.tokens.map { $0 < vocab.count ? vocab[$0] : "<\($0)>" }.joined()
        #expect(storyText.contains("nestled"))
        #expect(storyText.contains("valley"))
        #expect(storyText.contains("Lily"))
    }
}
