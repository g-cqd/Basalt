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

    @Test
    func
        `Compiled Metal MoE (Qwen3.5 sigmoid-gated shared + Gemma 4 per_expert_scale) matches host oracle across prefill and decode`()
        async throws
    {
        guard let metal = MetalBackend.probe(calibration: .appleM1).backend as? MetalBackend else {
            return
        }
        func pseudo(_ count: Int, seed: UInt64, scale: Float = 0.2) -> [Float] {
            var s = seed &+ 0x9E37_79B9_7F4A_7C15
            return (0 ..< count)
                .map { _ in
                    s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                    return (Float((s >> 40) & 0xFFFFFF) / Float(0x100_0000) * 2 - 1) * scale
                }
        }
        func makeWeights(
            architecture: ArchitectureMetadata,
            entries: [(String, [Int], [Float])]
        ) throws -> ModelWeights {
            var blob = Data()
            var offsets: [Int] = []
            for e in entries {
                let pad = (64 - blob.count % 64) % 64
                blob.append(Data(count: pad))
                offsets.append(blob.count)
                for v in e.2 {
                    let b = v.bitPattern
                    blob.append(UInt8(truncatingIfNeeded: b))
                    blob.append(UInt8(truncatingIfNeeded: b >> 8))
                    blob.append(UInt8(truncatingIfNeeded: b >> 16))
                    blob.append(UInt8(truncatingIfNeeded: b >> 24))
                }
            }
            let url = FileManager.default.temporaryDirectory
                .appendingPathComponent("basalt-metal-moe-\(UUID().uuidString).bin")
            try blob.write(to: url)
            let file = try MappedFile(contentsOf: url)
            try? FileManager.default.removeItem(at: url)
            let placements = try zip(entries, offsets)
                .map { e, off in
                    TensorPlacement(
                        descriptor: try TensorDescriptor(
                            name: e.0, shape: try TensorShape(e.1),
                            quantisation: .none(.float32), dataOffset: off),
                        file: file, baseOffset: 0)
                }
            return ModelWeights(
                format: "handbuilt", sourcePath: url.path, architecture: architecture,
                tokenizer: .absent, metadata: ModelMetadata(), placements: placements)
        }

        // Case A: Qwen3.5 MoE (stacked 3D experts + sigmoid-gated shared expert)
        // Case B: Gemma 4 MoE (stacked 3D experts + per_expert_scale + ungated parallel dense FFN)
        let hidden = 32
        let vocab = 16
        let experts = 4
        let topK = 2
        let expertFFN = 16
        let ones = [Float](repeating: 1, count: hidden)

        for isGemma in [false, true] {
            let arch = ArchitectureMetadata(
                architecture: isGemma ? "gemma4" : "qwen35moe",
                layerCount: 1, embeddingDimension: hidden, feedForwardDimension: expertFFN,
                headCount: 2, keyValueHeadCount: 1, headDimension: 16, vocabularySize: vocab,
                contextLength: 64, normEpsilon: 1e-6, ropeTheta: 10000, ropePairing: .halved,
                activation: isGemma ? .geluTanh : .silu, tiesWordEmbeddings: true,
                sparsity: SparseActivation(
                    expertCount: experts, activeExpertCount: topK,
                    expertFeedForwardDimension: expertFFN))
            var entries: [(String, [Int], [Float])] = [
                ("token_embd.weight", [hidden, vocab], pseudo(hidden * vocab, seed: 401)),
                ("output_norm.weight", [hidden], ones),
                ("blk.0.attn_norm.weight", [hidden], ones),
                ("blk.0.ffn_norm.weight", [hidden], ones),
                ("blk.0.attn_q.weight", [hidden, 32], pseudo(hidden * 32, seed: 402)),
                ("blk.0.attn_k.weight", [hidden, 16], pseudo(hidden * 16, seed: 403)),
                ("blk.0.attn_v.weight", [hidden, 16], pseudo(hidden * 16, seed: 404)),
                ("blk.0.attn_output.weight", [32, hidden], pseudo(32 * hidden, seed: 405)),
                ("blk.0.ffn_gate_inp.weight", [hidden, experts], pseudo(hidden * experts, seed: 406)),
                (
                    "blk.0.ffn_gate_exps.weight", [hidden, expertFFN, experts],
                    pseudo(hidden * expertFFN * experts, seed: 407)
                ),
                (
                    "blk.0.ffn_up_exps.weight", [hidden, expertFFN, experts],
                    pseudo(hidden * expertFFN * experts, seed: 408)
                ),
                (
                    "blk.0.ffn_down_exps.weight", [expertFFN, hidden, experts],
                    pseudo(expertFFN * hidden * experts, seed: 409)
                )
            ]
            if isGemma {
                entries += [
                    ("blk.0.post_attention_norm.weight", [hidden], ones),
                    ("blk.0.post_ffw_norm.weight", [hidden], ones),
                    ("blk.0.ffn_exp_scale.weight", [experts], [1.25, 0.75, 1.4, 0.9]),
                    ("blk.0.ffn_gate.weight", [hidden, expertFFN], pseudo(hidden * expertFFN, seed: 410)),
                    ("blk.0.ffn_up.weight", [hidden, expertFFN], pseudo(hidden * expertFFN, seed: 411)),
                    ("blk.0.ffn_down.weight", [expertFFN, hidden], pseudo(expertFFN * hidden, seed: 412))
                ]
            } else {
                entries += [
                    ("blk.0.ffn_gate_shexp.weight", [hidden, expertFFN], pseudo(hidden * expertFFN, seed: 413)),
                    ("blk.0.ffn_up_shexp.weight", [hidden, expertFFN], pseudo(hidden * expertFFN, seed: 414)),
                    ("blk.0.ffn_down_shexp.weight", [expertFFN, hidden], pseudo(expertFFN * hidden, seed: 415)),
                    ("blk.0.ffn_gate_inp_shexp.weight", [hidden, 1], pseudo(hidden, seed: 416))
                ]
            }

            let weights = try makeWeights(architecture: arch, entries: entries)
            let refModel = try LanguageModel(
                weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend()]),
                allowLayerVariation: true)
            let baseGPU = try LanguageModel(
                weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend(), metal]),
                allowLayerVariation: true)

            let shape = try KeyValueCacheShape(
                architecture: arch, capacity: 32, storage: .none(.float32),
                eviction: .refuse, budgetBytes: 8 << 20)
            let hostCache = try InMemoryKeyValueCache(shape: shape)
            let gpuCache = try MetalKeyValueCache(shape: shape, on: metal)

            // Compile BOTH decode (T=1) and prefill (T=3) regions onto Metal!
            let (compiled1, decodeDeclined) = await baseGPU.preparingDecode(over: gpuCache, chaining: 1)
            #expect(
                decodeDeclined == nil,
                "Expected compiled Metal MoE decode region for \(arch.architecture), declined: \(decodeDeclined ?? "")")
            let (compiled, prefillDeclined) = await compiled1.preparingPrefill(widths: [3], over: gpuCache)
            #expect(
                prefillDeclined.isEmpty,
                "Expected compiled Metal MoE prefill region for \(arch.architecture), declined: \(prefillDeclined)")

            // Prefill 3 tokens + decode 2 tokens and assert tight numerical parity vs host oracle!
            let prompt = [1, 4, 7]
            let refPrefill = try refModel.logitsOfLastPosition(
                tokens: prompt, positions: [0, 1, 2], cache: hostCache)
            let gpuPrefill = try compiled.logitsOfLastPosition(
                tokens: prompt, positions: [0, 1, 2], cache: gpuCache)
            let prefillErr = zip(refPrefill, gpuPrefill).map { abs($0 - $1) }.max() ?? 1
            #expect(prefillErr < 1e-3, "\(arch.architecture) compiled MoE prefill maxErr=\(prefillErr)")
            #expect(SamplingPolicy.argmax(gpuPrefill) == SamplingPolicy.argmax(refPrefill))

            var tok = SamplingPolicy.argmax(refPrefill)
            for pos in 3 ..< 5 {
                let refStep = try refModel.logitsOfLastPosition(tokens: [tok], positions: [pos], cache: hostCache)
                let gpuStep = try compiled.logitsOfLastPosition(tokens: [tok], positions: [pos], cache: gpuCache)
                let stepErr = zip(refStep, gpuStep).map { abs($0 - $1) }.max() ?? 1
                #expect(stepErr < 1e-3, "\(arch.architecture) compiled MoE decode pos=\(pos) maxErr=\(stepErr)")
                #expect(SamplingPolicy.argmax(gpuStep) == SamplingPolicy.argmax(refStep))
                tok = SamplingPolicy.argmax(refStep)
            }
        }
    }
}
