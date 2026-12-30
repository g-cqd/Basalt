import BasaltBackends
import BasaltFormats
import Foundation
import Testing

@testable import BasaltCore
@testable import BasaltMetal

/// Greedy decoding with the draft head proposing, against greedy decoding without it.
///
/// The tokens must be identical, by construction: what this suite can catch is a construction that is not what it claims,
/// such as a rejected guess whose state was not fully undone (the next token is then chosen from a context that holds a
/// token it should not) or a verify pass at the wrong positions. The acceptance it reports says the head is doing work.
@Suite("Hybrid speculative decoding", .serialized)
struct MetalHybridSpeculationTests {
    /// `stopAt`: the latest index at or before it in the plain run's continuation whose token appears there first, so that
    /// the stop lands deep in a run, inside whatever round speculation happens to be in.
    private func run(
        _ name: String, tokens: Int, stopAt: Int? = nil, verifySaves: Bool = false,
        compiledHead: Bool = false
    ) async throws {
        let url = MetalFixtures.models.appendingPathComponent(name)
        try MetalFixtures.requireCheckpoint(url)
        guard let backend = MetalFixtures.backend() else { return }
        let weights = try ModelLoader(formats: [GGUFFormat.self]).load(at: url)
        let model = try LanguageModel(
            weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend(), backend]))
        let prompt = MetalHybridCheckpointTests.prompt
        let shape = try KeyValueCacheShape(
            architecture: weights.architecture, capacity: 256, storage: .none(.float16),
            budgetBytes: 1 << 31)
        let probe = try MetalKeyValueCache(shape: shape, on: backend)
        let decoding = await model.preparingDecode(over: probe, chaining: 1)
        // The verify pass reads each weight once for both positions; the prompt's own chunk keeps the tiled GEMM.
        let verifying = await MetalKernel.$projectsTwoPositionsByGEMV.withValue(true) {
            await MetalKernel.$savesStateAfterFirstToken.withValue(verifySaves) {
                await decoding.model.preparingPrefill(widths: [2], over: probe)
            }
        }
        let prepared = await verifying.model.preparingPrefill(widths: [prompt.count], over: probe)
        #expect(verifying.declined.isEmpty && prepared.declined.isEmpty, "\(verifying.declined) \(prepared.declined)")
        let compiled = prepared.model
        let verify = try #require(compiled.compiledPrefills[2]?.compiled as? MetalCompiledGraph)
        let kernels = verify.program.steps.compactMap { step -> String? in
            guard case .fixed(let kernel) = step.kernel else { return nil }
            return kernel.rawValue
        }
        // Every quantised projection reads its weights once for both positions; an F32 one (bartowski's export keeps
        // the 1024 x 16 `ssm_beta` and `ssm_alpha` in F32) may stay a GEMM, it is too small to matter.
        #expect(kernels.contains { $0.hasPrefix("gemv2_") } && !kernels.contains { $0.hasPrefix("gemm_q") })

        func greedy(stop: Int?) async throws -> [Int] {
            let plainCache = try MetalKeyValueCache(shape: shape, on: backend)
            var options = GenerationOptions(maximumTokens: tokens, stopTokens: stop.map { [$0] } ?? [])
            options.decodeBatch = 1
            options.prefillChunk = prompt.count
            var produced: [Int] = []
            for try await token in try compiled.stream(prompt: prompt, options: options, cache: plainCache) {
                produced.append(token)
            }
            return produced
        }
        var stop: Int?
        if let stopAt {
            let free = try await greedy(stop: nil)
            let index = try #require((1 ... stopAt).reversed().first { !free[..<$0].contains(free[$0]) })
            print("SPECULATE stop at index \(index)")
            stop = free[index]
        }
        let plain = try await greedy(stop: stop)

        let head = try #require(try HybridDraftHead(of: compiled))
        let cache = try MetalKeyValueCache(shape: shape, on: backend)
        let headShape = try head.cacheShape(of: compiled, capacity: 256)
        let headCache: any KeyValueCache
        var region: CompiledDraftHead?
        if compiledHead {
            let device = try MetalKeyValueCache(shape: headShape, on: backend)
            let built = await head.compiled(for: compiled, over: device)
            let required: CompiledDraftHead = try #require(built.head, "\(built.declined ?? "no reason")")
            region = required
            headCache = device
        } else {
            headCache = try InMemoryKeyValueCache(shape: headShape)
        }
        // With the head compiled, the verify pass is compiled whole too: logits inside the region, read once for both rows.
        var verifier: CompiledHybridVerify?
        if compiledHead {
            let built = await MetalKernel.$projectsTwoPositionsByGEMV.withValue(true) {
                await MetalKernel.$savesStateAfterFirstToken.withValue(verifySaves) {
                    await CompiledHybridVerify.compiled(for: compiled, over: probe)
                }
            }
            let required: CompiledHybridVerify = try #require(built.verify, "\(built.declined ?? "no reason")")
            verifier = required
        }
        let speculation = HybridSpeculativeDecoding(
            model: compiled, head: head, compiledHead: region, verifier: verifier)
        let outcome = try speculation.generate(
            prompt: prompt, maximumTokens: tokens, stopTokens: stop.map { [$0] } ?? [], cache: cache,
            headCache: headCache)
        #expect(outcome.tokens == plain, "\(name): speculation changed the greedy text")
        #expect(outcome.accepted > 0, "\(name): the head had nothing accepted")
        let rejected = outcome.proposed - outcome.accepted
        // A verify pass of up to `skinnyMultiMaxBatch` tokens saves the state after its first token whether or not
        // `savesStateAfterFirstToken` asks (the graph builder turns it on for them), so the two-token pass always does.
        let saves = verifySaves || 2 <= MetalKernel.skinnyMultiMaxBatch
        #expect(
            outcome.restoredWithoutReplay == (saves ? rejected : 0),
            "\(outcome.restoredWithoutReplay) of \(rejected) rejections restored without a replay")
        if let region {
            // One head call per proposal, and one advance (or head) call per accepted guess to fill the skipped position.
            let totalHeadCalls =
                region.compiled.submissionCount + (region.advanceCompiled?.submissionCount ?? 0)
            #expect(totalHeadCalls == outcome.proposed + outcome.accepted)
        }
        if let verifier {
            #expect(verifier.compiled.submissionCount == outcome.proposed, "one verify pass a round")
        }
        print(
            "SPECULATE \(name)\(region == nil ? "" : " (compiled head)"): \(outcome.accepted) of \(outcome.proposed) accepted over \(outcome.tokens.count) tokens"
        )
    }

    @Test
    func `speculating with the draft head emits greedy decoding's tokens`() async throws {
        try await run("Qwen3.5-0.8B-Q8_0.gguf", tokens: 64)
    }

    @Test
    func `a stop token ends speculation where greedy decoding ends`() async throws {
        try await run("Qwen3.5-0.8B-Q8_0.gguf", tokens: 64, stopAt: 21)
    }

    /// The verify pass writes the state after its first token into the checkpoint as it runs, so a rejection restores it
    /// with nothing replayed and no round copies the state beforehand.
    @Test
    func `a verify pass that saves its own checkpoint gives the same tokens with no replay`() async throws {
        try await run("Qwen3.5-0.8B-Q8_0.gguf", tokens: 64, verifySaves: true)
        try await run("Qwen3.5-0.8B-Q8_0.gguf", tokens: 64, stopAt: 21, verifySaves: true)
    }

    /// The head as one compiled region instead of the per-operation path: the same tokens, and an acceptance that says the
    /// region proposes what the host head proposes.
    @Test
    func `a compiled draft head speculates to the same tokens`() async throws {
        try await run("Qwen3.5-0.8B-Q8_0.gguf", tokens: 64, verifySaves: true, compiledHead: true)
    }

    /// The 9B's verify pass is a packed-weight GEMM chunk (its unpacked weights would not fit), so this also holds that
    /// path to greedy decoding. Read through the `/tmp/basalt-models` link `bench.py`'s default set asks for.
    @Test
    func `the 9B speculates to greedy decoding's tokens too`() async throws {
        try await run("Ornith-1.5-9B-Q4_K_M.gguf", tokens: 32, verifySaves: true, compiledHead: true)
    }

    @Test
    func `a checkpoint without a draft head is declined by name`() throws {
        var fixture = GraphFixtures(width: 24, heads: 4, keyValueHeads: 2, headDimension: 6, feedForward: 14, layers: 1)
        fixture.fill()
        let weights = try fixture.build()
        let model = try LanguageModel(weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend()]))
        #expect(try HybridDraftHead(of: model) == nil)
    }
}
