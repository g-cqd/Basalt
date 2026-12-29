import BasaltCore
import BasaltFormats
import BasaltMetal
import Foundation
import Testing

@Suite("Wave P3 — Metal SWA Rings, Qwen4 Forward Pass, Inkling2 Loop & Metal Microscaling/Ternary Dequant")
struct WaveP3GPUWiringTests {
    // MARK: - 1. GGUFTokenizer O(N) Pre-Tokenization Speed & Accuracy

    @Test("GGUFTokenizer pre-tokenizes 15 KB prompt on qwen35 in < 500 ms instead of O(N^2) hang")
    func ggufTokenizerPreTokenizesFast() throws {
        var tokens: [String] = []
        for b: UInt8 in 33 ... 126 {
            tokens.append(String(UnicodeScalar(b)))
        }
        tokens.append("Ġ")
        let entries: [(String, MetadataValue)] = [
            ("tokenizer.ggml.model", .string("gpt2")),
            ("tokenizer.ggml.pre", .string("qwen35")),
            ("tokenizer.ggml.tokens", .array(tokens.map(MetadataValue.string))),
            (
                "tokenizer.ggml.merges",
                .array(["a b", "t h", "th e", "Ġ t", "Ġt h", "Ġth e"].map(MetadataValue.string))
            )
        ]
        let metadata = ModelMetadata(entries)
        let tokenizer = try GGUFTokenizer(metadata: metadata)
        let paragraph = "The quick brown fox jumps over 123 lazy dogs! Swift 6.4 Metal4 KIVI4.\n"
        let bigPrompt = String(repeating: paragraph, count: 220)
        let start = ContinuousClock.now
        let ids = tokenizer.encode(bigPrompt)
        let elapsed = ContinuousClock.now - start
        #expect(!ids.isEmpty)
        #expect(elapsed < .milliseconds(500), "15 KB prompt BPE encode took \(elapsed)")
    }

    // MARK: - 2. Metal GPU Dequantization Parity (MXFP4, NVFP4, TQ1_0, TQ2_0)

    @Test("Metal GPU dequantise matches CPU BlockDequantiser bit-for-bit on MXFP4, NVFP4, TQ1_0, TQ2_0")
    func metalMicroscalingAndTernaryDequantParity() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let cases: [(QuantisationScheme, Int)] = [
            (.mxfp4, 64),
            (.nvfp4, 128),
            (.tq1_0, 256),
            (.tq2_0, 256)
        ]
        for (scheme, cols) in cases {
            let rows = 3
            let totalElements = rows * cols
            let byteCount = try scheme.byteCount(forElements: totalElements)
            var raw = [UInt8](repeating: 0, count: byteCount)
            var rng: UInt64 = 0x5EED_C0DE_2026_0001
            for i in 0 ..< byteCount {
                rng = rng &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                raw[i] = UInt8((rng >> 32) & 0xFF)
            }
            if scheme == .tq1_0 {
                for b in 0 ..< (totalElements / 256) {
                    let h = Float16(0.5).bitPattern
                    raw[b * 54 + 52] = UInt8(h & 0xFF)
                    raw[b * 54 + 53] = UInt8(h >> 8)
                }
            } else if scheme == .tq2_0 {
                for b in 0 ..< (totalElements / 256) {
                    let h = Float16(0.25).bitPattern
                    raw[b * 66 + 64] = UInt8(h & 0xFF)
                    raw[b * 66 + 65] = UInt8(h >> 8)
                }
            } else if scheme == .mxfp4 {
                for b in 0 ..< (totalElements / 32) { raw[b * 17] = 127 }
            } else if scheme == .nvfp4 {
                for b in 0 ..< (totalElements / 64) {
                    for s in 0 ..< 4 { raw[b * 36 + s] = 0x38 }
                }
            }

            let data = Data(raw)
            let shape = try TensorShape([cols, rows])
            let desc = try TensorDescriptor(
                name: "w_\(scheme)", shape: shape, quantisation: scheme, dataOffset: 0)
            let view = try TensorView(descriptor: desc, bytes: data)

            var cpuOut = MutableTensor(dataType: .float32, shape: shape)
            try BlockDequantiser.dequantise(view, into: &cpuOut)
            var gpuOut = MutableTensor(dataType: .float32, shape: shape)
            try backend.dequantise(view, into: &gpuOut)

            let cpuVals = try cpuOut.toFloat32Array()
            let gpuVals = try gpuOut.toFloat32Array()
            #expect(cpuVals.count == gpuVals.count)
            var maxDiff: Float = 0
            for i in 0 ..< cpuVals.count {
                let diff = abs(cpuVals[i] - gpuVals[i])
                if diff > maxDiff { maxDiff = diff }
            }
            #expect(maxDiff <= 1e-6, "\(scheme) CPU vs Metal maxDiff=\(maxDiff)")
        }
    }

    // MARK: - 3. Metal SWA Per-Layer Ring KV Cache Parity & Memory Savings

    @Test("MetalKeyValueCache per-layer SWA saves memory and wraps local SWA layers identically to HostKeyValueCache")
    func metalSWARingParityAndSavings() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let caps = [4, 4, 64, 4, 4, 64]
        let evicts: [KeyValueCacheEviction] = [
            .slidingWindow, .slidingWindow, .refuse, .slidingWindow, .slidingWindow, .refuse
        ]
        let swaShape = try KeyValueCacheShape(
            layerCount: 6, keyValueHeadCount: 2, headDimension: 16, capacity: 64,
            storage: .none(.float16), eviction: .refuse, budgetBytes: 1 << 20,
            layerCapacities: caps, layerEvictions: evicts)
        let metalCache = try MetalKeyValueCache(shape: swaShape, on: backend)
        let hostLayers = try caps.map { cap throws(EngineError) in
            try KeyValueLayerShape(
                keyValueHeadCount: 2, keyDimension: 16, valueDimension: 16, capacity: cap)
        }
        let hostPlan = try KeyValueCachePlan(
            layers: hostLayers, storage: .none(.float16), budgetBytes: 1 << 20)
        let hostCache = try HostKeyValueCache(plan: hostPlan, evictions: evicts)

        let expectedSlots = 4 * 4 + 2 * 64
        #expect(metalCache.shape.totalLayerSlots == expectedSlots)
        #expect(metalCache.shape.capacity(ofLayer: 0) == 4)
        #expect(metalCache.shape.capacity(ofLayer: 2) == 64)
        #expect(metalCache.shape.eviction(ofLayer: 0) == .slidingWindow)
        #expect(metalCache.shape.eviction(ofLayer: 2) == .refuse)

        for step in 0 ..< 7 {
            let kVals = (0 ..< 32).map { Float(step * 100 + $0) * 0.01 }
            let vVals = (0 ..< 32).map { Float(step * 100 + $0 + 50) * 0.01 }
            var kTen = MutableTensor(dataType: .float32, shape: try TensorShape([16, 2, 1]))
            var vTen = MutableTensor(dataType: .float32, shape: try TensorShape([16, 2, 1]))
            kTen.withMutableSpan(of: Float.self) { dst in for i in 0 ..< 32 { dst[i] = kVals[i] } }
            vTen.withMutableSpan(of: Float.self) { dst in for i in 0 ..< 32 { dst[i] = vVals[i] } }
            for layer in [0, 2] {
                try metalCache.append(
                    keys: try kTen.view(named: "k"), values: try vTen.view(named: "v"),
                    layer: layer, tokenCount: 1)
                try hostCache.append(
                    keys: try kTen.view(named: "k"), values: try vTen.view(named: "v"),
                    layer: layer, tokenCount: 1)
            }
        }
        #expect(metalCache.length(ofLayer: 0) == 4)
        #expect(metalCache.evictedCount(ofLayer: 0) == 3)
        #expect(metalCache.length(ofLayer: 2) == 7)
        #expect(metalCache.evictedCount(ofLayer: 2) == 0)

        for layer in [0, 2] {
            let len = metalCache.length(ofLayer: layer)
            var mKeys = MutableTensor(dataType: .float32, shape: try TensorShape([16, len]))
            var hKeys = MutableTensor(dataType: .float32, shape: try TensorShape([16, len]))
            try metalCache.read(.keys, layer: layer, head: 1, into: &mKeys)
            try hostCache.read(.keys, layer: layer, head: 1, into: &hKeys)
            let mv = try mKeys.toFloat32Array()
            let hv = try hKeys.toFloat32Array()
            var maxDiff: Float = 0
            for i in 0 ..< mv.count { maxDiff = max(maxDiff, abs(mv[i] - hv[i])) }
            #expect(maxDiff < 1e-3, "layer \(layer) SWA Metal vs Host maxDiff=\(maxDiff)")
        }
    }

    // MARK: - 4. Qwen4 Forward Pass (mHC + QSA + Engram SSD Prefetch)

    @Test("Qwen4ForwardPass executes mHC multi-stream, QSA sparse attention, and Engram F_NOCACHE injection")
    func qwen4ForwardPassEndToEnd() throws {
        let mhc = try HyperConnectionConfig(streamCount: 4, lowRank: 2, sinkhornIterations: 15)
        let baseHidden: [Float] = [1.0, -0.5, 0.25, 2.0]
        let streams = try Qwen4ForwardPass.expandStreams(
            hidden: baseHidden, streamCount: 4, dimension: 4)
        let nextStreams = try Qwen4ForwardPass.stepHyperConnection(
            streams: streams, config: mhc, dimension: 4,
            weights: Qwen4ForwardPass.HyperConnectionWeights(
                pre: [0.25, 0.25, 0.25, 0.25],
                post: [0.5, 0.5, 0.5, 0.5],
                residualLogits: [Float](repeating: 0, count: 16))
        ) { x in x.map { $0 * 0.1 } }
        let collapsed = try Qwen4ForwardPass.collapseStreams(
            nextStreams, streamCount: 4, dimension: 4)
        for i in 0 ..< 4 {
            #expect(abs(collapsed[i] - baseHidden[i] * 1.05) < 1e-4)
        }

        let qsa = try SparseAttentionIndexerConfig(
            headCount: 2, headDimension: 4, topK: 8, compressRatio: 4)
        let totalTokens = 16
        var keys = [Float](repeating: 0, count: totalTokens * 4)
        var values = [Float](repeating: 0, count: totalTokens * 4)
        for t in 4 ..< 8 {
            keys[t * 4] = 5.0
            values[t * 4] = 10.0
        }
        for t in 12 ..< 16 {
            keys[t * 4 + 1] = 0.1
            values[t * 4 + 1] = 1.0
        }
        let attnOut = try Qwen4ForwardPass.sparseAttention(
            inputs: Qwen4ForwardPass.SparseAttentionInputs(
                query: [1, 0, 0, 0], keys: keys, values: values,
                headDimension: 4, totalTokens: totalTokens),
            config: qsa, scale: 0.5)
        #expect(attnOut[0] > 9.0, "QSA should attend strongly to selected block 1: got \(attnOut)")

        let engram = try EngramConfig(
            ngramSize: 2, headsPerNgram: 2, multipliers: [17, 31],
            headOffsets: [0, 8], headVocabSizes: [8, 8], layers: [0], tableSize: 16)
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("engram-p3-\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: tmp) }
        var tableFloats = [Float](repeating: 0, count: 16 * 4)
        for row in 0 ..< 16 {
            for d in 0 ..< 4 { tableFloats[row * 4 + d] = Float(row + 1) * 0.25 }
        }
        let rawTable = tableFloats.withUnsafeBytes { unsafe Data($0) }
        try rawTable.write(to: tmp)
        let engramDesc = try TensorDescriptor(
            name: "engram.weight", shape: try TensorShape([4, 16]),
            quantisation: .none(.float32), dataOffset: 0)
        let reader = try EngramTableReader(url: tmp, descriptor: engramDesc, baseOffset: 0)
        var h = [Float](repeating: 1.0, count: 4)
        try Qwen4ForwardPass.applyEngramInjection(
            tokens: [10, 20, 30], position: 2, hidden: &h,
            config: engram, reader: reader, gate: 1.0)
        #expect(h[0] > 1.0, "Engram injection must add non-zero gathered embedding")
    }

    // MARK: - 5. Inkling2 Partial-Core Loop Geometry Parity

    @Test("inkling2_loop maps logical layers across prelude -> repeated core -> epilogue with boundary norms")
    func inkling2LoopGeometryAndBoundaryNorms() {
        let arch = ArchitectureMetadata(
            architecture: "inkling2_loop",
            layerCount: 6,
            embeddingDimension: 32,
            feedForwardDimension: 64,
            headCount: 2,
            keyValueHeadCount: 2,
            headDimension: 16,
            vocabularySize: 64,
            contextLength: 64,
            normEpsilon: 1e-5,
            ropeTheta: 10_000,
            ropePairing: .interleaved,
            activation: .silu,
            tiesWordEmbeddings: false,
            loopCount: 2,
            loopRange: 1 ..< 3)
        #expect(arch.physicalLayerCount == 4)
        let mapped = (0 ..< 6).map { arch.physicalLayer(forLogical: $0) }
        #expect(mapped == [0, 1, 2, 1, 2, 3])
        let norms = (0 ..< 6).map { arch.appliesLoopBoundaryNorm(afterLogicalLayer: $0) }
        #expect(norms == [false, false, true, false, false, false])
    }
}
