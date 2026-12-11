import BasaltBackends
import BasaltCore
import BasaltFormats
import BasaltMetal
import Foundation
import Testing

@Suite("DFlash2 + TurboQuant tiled FlashAttention & KV truncation")
struct DFlash2TurboQuantTests {
    @Test func `live Nanbeige4.3-3B + DFlash2 with tq4 tiled FlashAttention prefill, KV truncation & multi-turn reuse`()
        async throws
    {
        let home = URL(fileURLWithPath: NSHomeDirectory())
        let targetURL = home.appendingPathComponent("Models/basalt/Nanbeige4.3-3B-Q4_K_M.gguf")
        let draftURL = home.appendingPathComponent("Models/basalt/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf")
        guard FileManager.default.fileExists(atPath: targetURL.path),
            FileManager.default.fileExists(atPath: draftURL.path),
            let metal = MetalFixtures.backend()
        else { return }

        let loader = ModelLoader(formats: [GGUFFormat.self])
        let targetWeights = try loader.load(at: targetURL)
        let draftWeights = try loader.load(at: draftURL)
        let tArch = targetWeights.architecture
        let dMeta = try #require(draftWeights.architecture.dflash)

        let dispatcher = BackendDispatcher(backends: [ReferenceBackend(), metal])
        let baseTarget = try LanguageModel(weights: targetWeights, dispatcher: dispatcher)
        var dflash = try DFlash2Model(dflashWeights: draftWeights, target: baseTarget)
        dflash.accelerator = try MetalDFlash2Accelerator(model: dflash, metal: metal)
        let tokenizer = try GGUFTokenizer(weights: targetWeights)

        let tShape = try KeyValueCacheShape(
            layerCount: tArch.layerCount,
            keyValueHeadCount: tArch.keyValueHeadCount,
            headDimension: tArch.headDimension,
            capacity: 256, storage: .tq4, eviction: .slidingWindow, budgetBytes: 1 << 28)
        let arCache = try MetalKeyValueCache(shape: tShape, on: metal)
        let specCache = try MetalKeyValueCache(shape: tShape, on: metal)
        let dShape = try dflash.cacheShape(capacity: 256, storage: .none(.float16))
        let draftCache = try MetalKeyValueCache(shape: dShape, on: metal)

        let prompt = tokenizer.encode(
            "Write a Swift function to compute factorial:\nfunc factorial(_ n: Int) -> Int {\n",
            addBOS: true)
        let (arReady, _) = await baseTarget.preparingDecode(over: arCache)
        let (arPrefilled, _) = await arReady.preparingPrefill(widths: [prompt.count], over: arCache)
        let (specTarget, specErr) = await baseTarget.preparingPrefill(
            widths: [prompt.count, dMeta.blockSize], over: specCache, captureLayerInputs: dMeta.targetLayers)
        #expect(specTarget.compiledPrefills[dMeta.blockSize] != nil, "tq4 verify compile failed: \(specErr)")

        let opts = GenerationOptions(maximumTokens: 24, policy: .greedy, stopTokens: [])
        let arTokens =
            try arPrefilled.generate(
                prompt: prompt, maximumTokens: 24, cache: arCache, policy: .greedy, stopTokens: []
            )
            .tokens
        let turn1 = try DFlash2SpeculativeRunner.generate(
            prompt: prompt, options: opts, target: specTarget, dflash: dflash,
            targetCache: specCache, draftCache: draftCache)
        #expect(turn1.tokens == arTokens, "DFlash2 + tq4 diverged from tq4 AR!")
        let t1Tau = (turn1.meanAcceptanceLength * 100).rounded() / 100
        #expect(turn1.meanAcceptanceLength > 2.0, "Expected strong acceptance under tq4, got \(t1Tau)")

        // Turn 2: truncate both target tq4 cache & draft f16 cache to shared prompt prefix and continue.
        let keep = max(1, prompt.count - 1)
        try specCache.truncate(toPosition: keep)
        try draftCache.truncate(toLength: keep)
        let turn2Prompt = prompt + tokenizer.encode("    // base case\n", addBOS: false)
        let turn2 = try DFlash2SpeculativeRunner.generate(
            prompt: turn2Prompt, options: GenerationOptions(maximumTokens: 16, policy: .greedy, stopTokens: []),
            target: specTarget, dflash: dflash, targetCache: specCache, draftCache: draftCache,
            cachedPrefixCount: keep)
        #expect(turn2.tokens.count == 16)
        let t2Tau = (turn2.meanAcceptanceLength * 100).rounded() / 100
        print(
            "[live-dflash2-tq4] turn1=lossless(24 tok, tau=\(t1Tau)) | turn2-prefix-reuse(keep=\(keep), 16 tok, tau=\(t2Tau))"
        )
    }
}
