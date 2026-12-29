import BasaltBackends
import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltCore
@testable import BasaltMetal

@Suite("Wave P0 — Tiled KIVI4 FlashAttention, PackedGEMM (Q6_K/MXFP4/NVFP4/TQ1/TQ2), BSKV v2 & Gemma4 k_eq_v")
struct WaveP0AGXAndCacheTests {
    // MARK: - t77: Tiled attention_flash_kivi4 / kivi2 Parity vs Host KIVI Oracle

    @Test("Tiled attention_flash_kivi4 prefill matches host KIVI4 forward oracle across multi-block prefix")
    func tiledKIVI4FlashAttentionPrefillParity() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        var fixture = GraphFixtures(
            width: 128, heads: 4, keyValueHeads: 2, headDimension: 64, feedForward: 256,
            layers: 2, pairing: .halved)
        fixture.fill(attentionBiases: false)
        let weights = try fixture.build(storage: .float32)
        let hostModel = try LanguageModel(
            weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend()]))
        let gpuBase = try LanguageModel(
            weights: weights,
            dispatcher: BackendDispatcher(backends: [ReferenceBackend(), backend]))

        let shape = try KeyValueCacheShape(
            architecture: fixture.architecture, capacity: 96, storage: .kivi4,
            eviction: .refuse, budgetBytes: 1 << 24)
        let hostCache = try InMemoryKeyValueCache(shape: shape)
        let gpuCache = try MetalKeyValueCache(shape: shape, on: backend)

        // Precompile width 16 (triggers `attention_flash_kivi4` since tokens >= 4 && kvCacheIsQuantised).
        let (gpuModel, compileErrors) = await gpuBase.preparingPrefill(widths: [16], over: gpuCache)
        #expect(
            compileErrors.isEmpty,
            "kivi4 prefill width 16 must compile with attention_flash_kivi4: \(compileErrors)"
        )

        // Prefill 40 tokens (crosses the 32-token KIVI block flush boundary + 8 residual slots).
        let tokens = (0 ..< 40).map { ($0 * 7 + 3) % fixture.architecture.vocabularySize }
        let positions = Array(0 ..< 40)
        let hostLogits = try hostModel.forward(tokens: tokens, positions: positions, cache: hostCache)
        let gpuLogits = try gpuModel.forward(tokens: tokens, positions: positions, cache: gpuCache)

        let hVals = try hostLogits.toFloat32Array()
        let gVals = try gpuLogits.toFloat32Array()
        #expect(hVals.count == gVals.count)
        var maxDiff: Float = 0
        for i in 0 ..< hVals.count { maxDiff = max(maxDiff, abs(hVals[i] - gVals[i])) }
        #expect(maxDiff < 5e-2, "attention_flash_kivi4 vs host KIVI4 maxDiff=\(maxDiff)")
    }

    // MARK: - t78: PackedGEMM Parity for Q6_K, MXFP4, NVFP4, TQ1_0, TQ2_0

    @Test(
        "PackedGEMM matches CPU BlockDequantiser reference matmul for Q6_K, MXFP4, NVFP4, TQ1_0, TQ2_0",
        arguments: [QuantisationScheme.q6_K, .mxfp4, .nvfp4, .tq1_0, .tq2_0])
    func packedGEMMParity(_ scheme: QuantisationScheme) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let rows = 8
        let inner = 256
        let cols = 64
        let byteCount = try scheme.byteCount(forElements: cols * inner)
        var raw = [UInt8](repeating: 0, count: byteCount)
        var rng: UInt64 = 0xBEEF_2026_0001_0007
        for i in 0 ..< byteCount {
            rng = rng &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            raw[i] = UInt8((rng >> 32) & 0xFF)
        }
        let blocksPerRow = inner / max(scheme.blockElementCount, 1)
        let totalBlocks = cols * blocksPerRow
        switch scheme {
            case .q6_K:
                let h = Float16(0.005).bitPattern
                for b in 0 ..< totalBlocks {
                    raw[b * 210 + 208] = UInt8(h & 0xFF)
                    raw[b * 210 + 209] = UInt8(h >> 8)
                }
            case .mxfp4:
                for b in 0 ..< totalBlocks { raw[b * 17] = 125 }
            case .nvfp4:
                for b in 0 ..< totalBlocks {
                    for s in 0 ..< 4 { raw[b * 36 + s] = 0x30 }
                }
            case .tq1_0:
                let h = Float16(0.25).bitPattern
                for b in 0 ..< totalBlocks {
                    raw[b * 54 + 52] = UInt8(h & 0xFF)
                    raw[b * 54 + 53] = UInt8(h >> 8)
                }
            case .tq2_0:
                let h = Float16(0.25).bitPattern
                for b in 0 ..< totalBlocks {
                    raw[b * 66 + 64] = UInt8(h & 0xFF)
                    raw[b * 66 + 65] = UInt8(h >> 8)
                }
            default: break
        }

        let wShape = try TensorShape([inner, cols])
        let wDesc = try TensorDescriptor(
            name: "w", shape: wShape, quantisation: scheme, dataOffset: 0)
        let wView = try TensorView(descriptor: wDesc, bytes: Data(raw))

        var wF32 = MutableTensor(dataType: .float32, shape: wShape)
        try BlockDequantiser.dequantise(wView, into: &wF32)
        let wArr = try wF32.toFloat32Array()

        let xArr = GraphFixtures.values(count: rows * inner, seed: 77, scale: 0.25)
        var xTen = MutableTensor(dataType: .float32, shape: try TensorShape([inner, rows]))
        xTen.withMutableSpan(of: Float.self) { dst in for i in 0 ..< xArr.count { dst[i] = xArr[i] } }

        var refOut = [Float](repeating: 0, count: rows * cols)
        for r in 0 ..< rows {
            for c in 0 ..< cols {
                var sum: Float = 0
                for k in 0 ..< inner { sum += xArr[r * inner + k] * wArr[c * inner + k] }
                refOut[r * cols + c] = sum
            }
        }

        let xVal = GraphValue(name: "x", shape: try TensorShape([inner, rows]), dataType: .float32)
        let yVal = GraphValue(name: "y", shape: try TensorShape([cols, rows]), dataType: .float32)
        let graph = ComputeGraph(
            name: "packed_gemm_\(scheme)",
            inputs: [xVal],
            outputs: [yVal],
            constants: ["w": wView],
            nodes: [GraphNode(operation: .matmul, inputs: ["x", "w"], output: yVal)])
        let region = try await backend.compile(graph)

        var outputs: [String: MutableTensor] = [
            "y": MutableTensor(dataType: .float32, shape: try TensorShape([cols, rows]))
        ]
        try region.execute(inputs: ["x": try xTen.view(named: "x")], outputs: &outputs, cache: nil)
        let gpuOut = try #require(outputs["y"]).toFloat32Array()
        #expect(gpuOut.count == refOut.count)
        var maxDiff: Float = 0
        for i in 0 ..< refOut.count { maxDiff = max(maxDiff, abs(gpuOut[i] - refOut[i])) }
        #expect(maxDiff < 5e-2, "\(scheme) PackedGEMM vs CPU maxDiff=\(maxDiff)")
    }

    // MARK: - t79: BSKV v2 Disk Prefix Cache (KIVI4 Round-Trip, SHA-256 Tamper Rejection, 0600 Mode)

    @Test("SSDPrefixCacheStore BSKV v2 round-trips KIVI4 cache, enforces 0600 mode, and rejects tampered bytes")
    func bskvV2KIVI4RoundTripAndTamperRejection() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-bskv2-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let shape = try KeyValueCacheShape(
            layerCount: 2, keyValueHeadCount: 2, headDimension: 64, capacity: 96,
            storage: .kivi4, eviction: .refuse, budgetBytes: 1 << 24)
        let srcCache = try MetalKeyValueCache(shape: shape, on: backend)
        let dstCache = try MetalKeyValueCache(shape: shape, on: backend)

        let tokCount = 40
        let kVals = GraphFixtures.values(count: tokCount * 2 * 64, seed: 303, scale: 1.2)
        let vVals = GraphFixtures.values(count: tokCount * 2 * 64, seed: 404, scale: 1.5)
        var kTen = MutableTensor(dataType: .float32, shape: try TensorShape([2 * 64, tokCount]))
        var vTen = MutableTensor(dataType: .float32, shape: try TensorShape([2 * 64, tokCount]))
        kTen.withMutableSpan(of: Float.self) { dst in for i in 0 ..< kVals.count { dst[i] = kVals[i] } }
        vTen.withMutableSpan(of: Float.self) { dst in for i in 0 ..< vVals.count { dst[i] = vVals[i] } }
        for layer in 0 ..< 2 {
            try srcCache.append(
                keys: try kTen.view(named: "k"), values: try vTen.view(named: "v"),
                layer: layer, tokenCount: tokCount)
        }

        let tokens = Array(100 ..< (100 + tokCount))
        let store = try SSDPrefixCacheStore(directory: dir, maxBytes: 16 * 1024 * 1024)
        let exported = try srcCache.exportPrefixSnapshot(modelFingerprint: "qwen38-test", tokens: tokens)
        try store.save(exported)

        let key = SSDPrefixCacheStore.cacheKey(modelFingerprint: "qwen38-test", tokens: tokens)
        let fileURL = dir.appendingPathComponent("\(key).bskv")
        let fileAttrs = try FileManager.default.attributesOfItem(atPath: fileURL.path)
        let posixMode = (fileAttrs[.posixPermissions] as? NSNumber)?.intValue ?? 0
        #expect(posixMode == 0o600, "BSKV v2 file must have 0600 permissions, got \(String(posixMode, radix: 8))")

        let loaded = try #require(store.load(modelFingerprint: "qwen38-test", tokens: tokens))
        try dstCache.restorePrefixSnapshot(loaded)
        #expect(dstCache.length(ofLayer: 0) == tokCount)
        #expect(dstCache.length(ofLayer: 1) == tokCount)
        for layer in 0 ..< 2 {
            for plane in [KeyValuePlane.keys, .values] {
                var sOut = MutableTensor(dataType: .float32, shape: try TensorShape([64, tokCount]))
                var dOut = MutableTensor(dataType: .float32, shape: try TensorShape([64, tokCount]))
                try srcCache.read(plane, layer: layer, head: 1, into: &sOut)
                try dstCache.read(plane, layer: layer, head: 1, into: &dOut)
                #expect(try sOut.toFloat32Array() == dOut.toFloat32Array())
            }
        }

        var tampered = try Data(contentsOf: fileURL)
        tampered[tampered.count / 2] ^= 0x01
        try tampered.write(to: fileURL)
        #expect(throws: EngineError.self) {
            _ = try SSDPrefixCacheStore.decodeSnapshot(tampered)
        }
        #expect(store.load(modelFingerprint: "qwen38-test", tokens: tokens) == nil)
        #expect(!FileManager.default.fileExists(atPath: fileURL.path))
    }

    // MARK: - t80: Gemma 4 k_eq_v Missing attn_v.weight Alias Resolution

    @Test("Gemma 4 layer omitting attn_v.weight passes LayerTensorNames.requiredTensors via attn_k.weight alias")
    func gemma4KEqVAllowsMissingAttnV() throws {
        let arch = ArchitectureMetadata(
            architecture: "gemma4",
            layerCount: 1,
            embeddingDimension: 64,
            feedForwardDimension: 128,
            headCount: 2,
            keyValueHeadCount: 2,
            headDimension: 32,
            vocabularySize: 24,
            contextLength: 4096,
            normEpsilon: 1e-5,
            ropeTheta: 10_000,
            ropePairing: .halved,
            activation: .silu,
            tiesWordEmbeddings: false)
        var base = GraphFixtures(architecture: arch)
        base.fill(attentionBiases: false)
        var withoutV = GraphFixtures(architecture: arch)
        for tensor in base.tensors where tensor.name != "blk.0.attn_v.weight" {
            withoutV.set(tensor.name, shape: tensor.shape, values: tensor.values)
        }
        let weights = try withoutV.build(storage: .float32)

        let names = try LayerTensorNames(layer: 0, in: weights)
        let required = names.requiredTensors(in: weights, sharesKV: false)
        #expect(!required.contains("blk.0.attn_v.weight"))
        #expect(required.contains("blk.0.attn_k.weight"))

        let support = try ArchitectureSupport(of: weights)
        #expect(support.usesGemma4Attention)
        let layer = try TransformerLayer(
            layer: 0, of: weights,
            dispatcher: BackendDispatcher(backends: [ReferenceBackend()]),
            support: support)
        #expect(layer.tiesKeyAndValue)
    }
}
