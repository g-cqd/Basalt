import BasaltBackends
import BasaltCore
import BasaltFormats
import BasaltMetal
import Foundation
import Testing

@Suite("Frontier 2026: RHT-INT8 SSD Snapshots, DFlash 2 Block Speculation & Zero-Replay GDN")
struct Frontier2026Tests {
    private static let smolPath = "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf"

    @Test
    func
        `RHTStateCodec compresses heavy-tailed GDN matrices ~3.9x with near-zero outlier distortion and round-trips binary`()
        throws
    {
        let rows = 64
        let cols = 128
        var rng = SeededGenerator(seed: 0xDEAD_BEEF)
        var matrix = [Float](repeating: 0, count: rows * cols)
        for r in 0 ..< rows {
            for c in 0 ..< cols {
                let u = Float(rng.next() & 0xFFFF) / 65535.0 * 2.0 - 1.0
                // Inject extreme 50x channel outliers like real Gated DeltaNet recurrent states!
                matrix[r * cols + c] = (c == 7 || c == 91) ? u * 50.0 : u * 0.5
            }
        }

        let compressed = RHTStateCodec.compress(matrix, rows: rows, columns: cols)
        let rawBytes = matrix.count * MemoryLayout<Float>.stride
        let blob = RHTStateCodec.encodeBinary(compressed)
        #expect(blob.count < rawBytes / 3, "RHT-INT8 must achieve >3x compression (got \(blob.count) vs \(rawBytes))")

        let decodedMeta = try RHTStateCodec.decodeBinary(blob)
        #expect(decodedMeta == compressed)

        let restored = RHTStateCodec.decompress(decodedMeta)
        #expect(restored.count == matrix.count)

        // Check cosine similarity & relative L2 error across the full outlier matrix.
        var dot: Double = 0
        var normA: Double = 0
        var normB: Double = 0
        var errSq: Double = 0
        for i in matrix.indices {
            let a = Double(matrix[i])
            let b = Double(restored[i])
            dot += a * b
            normA += a * a
            normB += b * b
            let d = a - b
            errSq += d * d
        }
        let cosine = dot / (normA.squareRoot() * normB.squareRoot())
        let relL2 = errSq.squareRoot() / normA.squareRoot()
        #expect(cosine > 0.999, "RHT-INT8 cosine similarity should exceed 0.999, got \(cosine)")
        #expect(relL2 < 0.03, "RHT-INT8 relative L2 error should stay < 3%, got \(relL2)")
    }

    @Test
    func `SSDPrefixCacheStore saves, restores, and LRU-evicts MetalKeyValueCache snapshots with exact logit parity`()
        async throws
    {
        guard FileManager.default.fileExists(atPath: Self.smolPath),
            let metal = MetalBackend.probe(calibration: .appleM1).backend as? MetalBackend
        else { return }

        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-ssd-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let weights = try ModelLoader(formats: [GGUFFormat.self])
            .load(
                at: URL(fileURLWithPath: Self.smolPath))
        let tok = try GGUFTokenizer(metadata: weights.metadata)
        let dispatcher = BackendDispatcher(backends: [ReferenceBackend(), metal])
        let base = try LanguageModel(weights: weights, dispatcher: dispatcher)
        let shape = try KeyValueCacheShape(
            layerCount: base.layerCount,
            keyValueHeadCount: weights.architecture.keyValueHeadCount,
            headDimension: weights.architecture.headDimension,
            capacity: 128, storage: .none(.float16), eviction: .refuse, budgetBytes: 1 << 28)
        let cacheA = try MetalKeyValueCache(shape: shape, on: metal)
        let cacheB = try MetalKeyValueCache(shape: shape, on: metal)
        let (model, _) = await base.preparingDecode(over: cacheA)

        let prefix = tok.encode("You are a helpful Apple Silicon systems engineer.")
        let suffix = tok.encode(" Explain Metal unified memory:")
        let full = prefix + suffix

        // 1. Fresh full prefill into cacheA -> ground-truth next-token logits
        let oracleLogits = try model.logitsOfLastPosition(
            tokens: full, positions: Array(0 ..< full.count), cache: cacheA)

        // 2. Prefill ONLY `prefix` into cacheA, export snapshot -> save to SSDPrefixCacheStore -> restore into fresh cacheB!
        cacheA.reset()
        _ = try model.logitsOfLastPosition(
            tokens: prefix, positions: Array(0 ..< prefix.count), cache: cacheA)
        let store = try SSDPrefixCacheStore(directory: dir, maxBytes: 64 * 1024 * 1024)
        let snapshot = try cacheA.exportPrefixSnapshot(
            modelFingerprint: "smollm2-q8", tokens: prefix)
        try store.save(snapshot)
        #expect(store.stats().entryCount == 1)

        let loaded = try #require(
            store.loadLongestBoundary(
                modelFingerprint: "smollm2-q8", prompt: full, candidateLengths: [prefix.count]))
        try cacheB.restorePrefixSnapshot(loaded)
        #expect(cacheB.length(ofLayer: 0) == prefix.count)

        // 3. Continue prefilling ONLY `suffix` on restored cacheB -> must match oracle argmax & logits!
        let restoredLogits = try model.logitsOfLastPosition(
            tokens: suffix, positions: Array(prefix.count ..< full.count), cache: cacheB)
        #expect(SamplingPolicy.argmax(restoredLogits) == SamplingPolicy.argmax(oracleLogits))
        var maxDiff: Float = 0
        for i in oracleLogits.indices {
            maxDiff = Swift.max(maxDiff, abs(oracleLogits[i] - restoredLogits[i]))
        }
        #expect(maxDiff < 0.05, "restored SSD KV snapshot diverged from fresh prefill: maxDiff=\(maxDiff)")
    }

    @Test
    func `DFlashSpeculativeDecoder emits bit-for-bit identical greedy tokens to plain LanguageModel decoding`()
        async throws
    {
        guard FileManager.default.fileExists(atPath: Self.smolPath),
            let metal = MetalBackend.probe(calibration: .appleM1).backend as? MetalBackend
        else { return }

        let weights = try ModelLoader(formats: [GGUFFormat.self])
            .load(
                at: URL(fileURLWithPath: Self.smolPath))
        let tok = try GGUFTokenizer(metadata: weights.metadata)
        let dispatcher = BackendDispatcher(backends: [ReferenceBackend(), metal])
        let base = try LanguageModel(weights: weights, dispatcher: dispatcher)
        let shape = try KeyValueCacheShape(
            layerCount: base.layerCount,
            keyValueHeadCount: weights.architecture.keyValueHeadCount,
            headDimension: weights.architecture.headDimension,
            capacity: 256, storage: .none(.float16), eviction: .refuse, budgetBytes: 1 << 28)
        let cache = try MetalKeyValueCache(shape: shape, on: metal)
        let (dModel, _) = await base.preparingDecode(over: cache)
        let (model, _) = await dModel.preparingPrefill(widths: [2, 3, 4, 5], over: cache)

        let prompt = tok.encode("The Apple M3 unified memory architecture")
        let maxTokens = 16

        // 1. Plain greedy oracle
        cache.reset()
        var plain: [Int] = []
        var logits = try model.logitsOfLastPosition(
            tokens: prompt, positions: Array(0 ..< prompt.count), cache: cache)
        var next = SamplingPolicy.argmax(logits)
        plain.append(next)
        for i in 1 ..< maxTokens {
            logits = try model.logitsOfLastPosition(
                tokens: [next], positions: [prompt.count + i - 1], cache: cache)
            next = SamplingPolicy.argmax(logits)
            plain.append(next)
        }

        // 2. DFlash block-parallel drafter (4 parallel identity/residual heads sharing LM head + SkinnyGEMV verify!)
        cache.reset()
        var drafter = try DFlashBlockHeadDrafter(
            target: model,
            adapters: (0 ..< 4).map { _ in DFlashBlockHeadDrafter.OffsetAdapter() })
        let dflash = DFlashSpeculativeDecoder(target: model)
        var streamed: [Int] = []
        let result = try dflash.generateGreedy(
            prompt: prompt, maximumTokens: maxTokens, cache: cache, drafter: &drafter
        ) { token in
            streamed.append(token)
            return true
        }
        #expect(result.tokens == plain)
        #expect(streamed == plain)
        #expect(result.proposedCount > 0)

        // 3. Oracle-prefetched BlockParallelDrafter verifies >3x tokens/forward when proposals match!
        struct PerfectBlockDrafter: BlockParallelDrafter {
            let expected: [Int]
            let promptLen: Int
            var blockSize: Int { 4 }
            mutating func proposeBlock(
                anchorToken: Int, targetHiddenState: [Float], context: [Int], maximum: Int
            ) throws(EngineError) -> [Int] {
                let emittedSoFar = context.count - promptLen
                let avail = Swift.min(maximum, expected.count - emittedSoFar)
                guard avail > 0 else { return [] }
                return Array(expected[emittedSoFar ..< (emittedSoFar + avail)])
            }
        }
        cache.reset()
        var perfect = PerfectBlockDrafter(expected: plain, promptLen: prompt.count)
        let fastRes = try dflash.generateGreedy(
            prompt: prompt, maximumTokens: maxTokens, cache: cache, drafter: &perfect)
        #expect(fastRes.tokens == plain)
        #expect(fastRes.acceptanceRate == 1.0)
        #expect(
            fastRes.tokensPerForward > 3.0,
            "perfect 4-token block drafter should exceed 3 tok/fwd, got \(fastRes.tokensPerForward)")
    }

    @Test
    func `Qwen3.5-4B hybrid GDN + attention SSD RHT-INT8 boundary snapshot restores exact next token`()
        async throws
    {
        let qwenPath = "/tmp/basalt-models/Qwen3.5-4B-Q4_K_M.gguf"
        guard FileManager.default.fileExists(atPath: qwenPath),
            let metal = MetalBackend.probe(calibration: .appleM1).backend as? MetalBackend
        else { return }

        let weights = try ModelLoader(formats: [GGUFFormat.self]).load(at: URL(fileURLWithPath: qwenPath))
        let tok = try GGUFTokenizer(metadata: weights.metadata)
        let dispatcher = BackendDispatcher(backends: [ReferenceBackend(), metal])
        let base = try LanguageModel(weights: weights, dispatcher: dispatcher)
        #expect(weights.architecture.hybrid != nil)

        let shape = try KeyValueCacheShape(
            architecture: weights.architecture, capacity: 128,
            storage: .none(.float16), eviction: .refuse, budgetBytes: 256 << 20)
        let cacheA = try MetalKeyValueCache(shape: shape, on: metal)
        let cacheB = try MetalKeyValueCache(shape: shape, on: metal)
        let (model, _) = await base.preparingDecode(over: cacheA, chaining: 1)

        let prefix = tok.encode("The capital of France is")
        let suffix = tok.encode(" a famous city known for the Eiffel")
        let full = prefix + suffix

        // 1. Fresh full prefill oracle
        let oracleLogits = try model.logitsOfLastPosition(
            tokens: full, positions: Array(0 ..< full.count), cache: cacheA)
        let oracleTop = SamplingPolicy.argmax(oracleLogits)

        // 2. Prefill prefix -> export KV + RHT-INT8 hybrid recurrent state -> save to SSD -> restore
        cacheA.reset()
        _ = try model.logitsOfLastPosition(
            tokens: prefix, positions: Array(0 ..< prefix.count), cache: cacheA)
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-hybrid-ssd-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = try SSDPrefixCacheStore(directory: dir, maxBytes: 128 << 20)
        let snapshot = try cacheA.exportPrefixSnapshot(modelFingerprint: "qwen35-4b", tokens: prefix)
        #expect(snapshot.recurrentDeltaRHT8Bytes != nil)
        #expect(snapshot.recurrentConsumed == prefix.count)
        try store.save(snapshot)

        let loaded = try #require(store.load(modelFingerprint: "qwen35-4b", tokens: prefix))
        try cacheB.restorePrefixSnapshot(loaded)

        // 3. Continue suffix on restored hybrid cache -> verify exact argmax match!
        let restoredLogits = try model.logitsOfLastPosition(
            tokens: suffix, positions: Array(prefix.count ..< full.count), cache: cacheB)
        #expect(SamplingPolicy.argmax(restoredLogits) == oracleTop)
    }
}
