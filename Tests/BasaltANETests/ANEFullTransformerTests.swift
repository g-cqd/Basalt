import BasaltBackends
import BasaltCore
import BasaltFormats
import Foundation
import Testing

@testable import BasaltANE

/// Verifies `ANEFullTransformer` — compiling an entire multi-layer LLM (all attention + RoPE +
/// multi-head GQA causal attention + FFN + final norm) into fused Apple Neural Engine stage(s)
/// with ZERO per-layer CPU round-trips — for both:
/// 1. **The Killer Combo**: fused ANE prefill populating a `KeyValueCache` + exact greedy parity
///    with `LanguageModel` host oracle on real `SmolLM2-135M-Instruct-f16.gguf`.
/// 2. **Pure ANE End-to-End**: multi-chunk prefill + `S = 1` fused ANE decode matching oracle tokens!
@Suite("Full Fused ANE Transformer Engine (Killer Combo + Pure ANE)")
struct ANEFullTransformerTests {
    @Test(.enabled(if: ANERuntime.isAvailable))
    func `Full fused ANE prefill + pure ANE decode matches LanguageModel oracle on SmolLM2-135M-f16`()
        async throws
    {
        let modelPath = "/tmp/basalt-models/SmolLM2-135M-Instruct-f16.gguf"
        guard FileManager.default.fileExists(atPath: modelPath) else { return }

        let weights = try ModelLoader(formats: [GGUFFormat.self])
            .load(
                at: URL(fileURLWithPath: modelPath))
        let tok = try GGUFTokenizer(metadata: weights.metadata)
        let dispatcher = BackendDispatcher(backends: [ReferenceBackend()])
        let oracleModel = try LanguageModel(weights: weights, dispatcher: dispatcher)

        // Compile full 30-layer SmolLM2-135M onto ANE (prefill chunk S=32, pastC=128, + S=1 decode)!
        let aneEngine = try await ANEFullTransformer.compile(
            weights: weights, prefillChunkWidth: 32, pastCapacity: 128, compileDecode: true)
        #expect(aneEngine.stageCount >= 1)

        let prompt = tok.encode("The capital of France is Paris, and the capital of Germany is")
        let shape = try KeyValueCacheShape(
            architecture: weights.architecture, capacity: 128, storage: .none(.float16),
            eviction: .refuse, budgetBytes: 64 << 20)
        let oracleCache = try InMemoryKeyValueCache(shape: shape)
        let handoffCache = try InMemoryKeyValueCache(shape: shape)

        // 1. Oracle prefill + 4 greedy decode steps
        let oraclePrefillLogits = try oracleModel.logitsOfLastPosition(
            tokens: prompt, positions: Array(0 ..< prompt.count), cache: oracleCache)
        let oracleFirst = SamplingPolicy.argmax(oraclePrefillLogits)
        var oracleTokens = [oracleFirst]
        var cur = oracleFirst
        for step in 0 ..< 3 {
            let logits = try oracleModel.logitsOfLastPosition(
                tokens: [cur], positions: [prompt.count + step], cache: oracleCache)
            cur = SamplingPolicy.argmax(logits)
            oracleTokens.append(cur)
        }

        // 2. Killer Combo: Full fused ANE prefill -> populates `handoffCache` -> oracle continues decode!
        let aneLastHidden = try aneEngine.prefillNormalisedLastState(
            tokens: prompt, into: handoffCache)
        #expect(handoffCache.length(ofLayer: 0) == prompt.count)
        let anePrefillLogits = try aneEngine.projectLogits(
            normalisedState: aneLastHidden, dispatcher: dispatcher)
        let aneFirst = SamplingPolicy.argmax(anePrefillLogits)
        #expect(
            aneFirst == oracleFirst,
            "Fused ANE prefill top token \(aneFirst) != oracle \(oracleFirst)")

        var handoffTokens = [aneFirst]
        var hCur = aneFirst
        for step in 0 ..< 3 {
            let logits = try oracleModel.logitsOfLastPosition(
                tokens: [hCur], positions: [prompt.count + step], cache: handoffCache)
            hCur = SamplingPolicy.argmax(logits)
            handoffTokens.append(hCur)
        }
        #expect(
            handoffTokens == oracleTokens,
            "Killer Combo KV handoff decode \(handoffTokens) != oracle \(oracleTokens)")

        // 3. Pure ANE end-to-end decode (`S = 1`, zero GPU): continue directly from ANE's internal KV!
        var pureANETokens = [aneFirst]
        var aCur = aneFirst
        for step in 0 ..< 3 {
            let hidden = try aneEngine.decodeNormalisedState(
                token: aCur, position: prompt.count + step)
            let logits = try aneEngine.projectLogits(
                normalisedState: hidden, dispatcher: dispatcher)
            aCur = SamplingPolicy.argmax(logits)
            pureANETokens.append(aCur)
        }
        #expect(
            pureANETokens == oracleTokens,
            "Pure ANE S=1 decode \(pureANETokens) != oracle \(oracleTokens)")
    }
}
