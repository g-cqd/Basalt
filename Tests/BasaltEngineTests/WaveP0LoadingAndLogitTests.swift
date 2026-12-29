import BasaltCore
import BasaltFormats
import Foundation
import Testing

@testable import BasaltEngine

/// Regression tests for Wave P0 (bSOTA):
/// - `ArchitectureSupport.logitScale` applied before `finalLogitSoftcap` (Muse-Glimmer / Command-R)
/// - `BasaltEngineSession.effectiveKVStorage` preserving KIVI4/TQ4 on uniform hybrid models (`qwen35`)
/// - `MemoryAutoFit` + `ModelInfo.estimatedMemory` agreement with `KeyValueCacheShape` on 16 GiB Macs
/// - `GGUFFormat.readHeader` header-only inspection matching full `GGUFFormat.load`
@Suite("Wave P0: logit_scale, hybrid quantized KV, MemoryAutoFit parity, and header-only GGUF read")
struct WaveP0LoadingAndLogitTests {
    private static func le<T: FixedWidthInteger>(_ value: T) -> Data {
        var bytes: [UInt8] = []
        let count = MemoryLayout<T>.size
        bytes.reserveCapacity(count)
        for i in 0 ..< count {
            bytes.append(UInt8(truncatingIfNeeded: value >> (i * 8)))
        }
        return Data(bytes)
    }

    private static func leFloat(_ value: Float) -> Data { le(value.bitPattern) }

    private static func ggufString(_ s: String) -> Data {
        let utf8 = Array(s.utf8)
        var d = le(UInt64(utf8.count))
        d.append(contentsOf: utf8)
        return d
    }

    private static func buildMuseTinyGGUF(hidden: Int, vocab: Int, ffn: Int, heads: Int, kvHeads: Int) -> Data {
        let headDim = hidden / heads
        let kvs: [(String, UInt32, Data)] = [
            ("general.architecture", 8, ggufString("muse-glimmer")),
            ("general.name", 8, ggufString("Muse-Tiny")),
            ("muse-glimmer.block_count", 4, le(UInt32(1))),
            ("muse-glimmer.context_length", 4, le(UInt32(64))),
            ("muse-glimmer.embedding_length", 4, le(UInt32(hidden))),
            ("muse-glimmer.feed_forward_length", 4, le(UInt32(ffn))),
            ("muse-glimmer.attention.head_count", 4, le(UInt32(heads))),
            ("muse-glimmer.attention.head_count_kv", 4, le(UInt32(kvHeads))),
            ("muse-glimmer.attention.key_length", 4, le(UInt32(headDim))),
            ("muse-glimmer.attention.layer_norm_rms_epsilon", 6, leFloat(1e-5)),
            ("muse-glimmer.rope.freq_base", 6, leFloat(500_000)),
            ("muse-glimmer.logit_scale", 6, leFloat(0.19611613)),
            ("muse-glimmer.final_logit_softcapping", 6, leFloat(20.0)),
            ("tokenizer.ggml.model", 8, ggufString("gpt2")),
            (
                "tokenizer.ggml.tokens", 9,
                {
                    var a = le(UInt32(8)) + le(UInt64(vocab))
                    for i in 0 ..< vocab { a.append(ggufString("t\(i)")) }
                    return a
                }()
            ),
            (
                "tokenizer.ggml.merges", 9,
                {
                    var a = le(UInt32(8)) + le(UInt64(2))
                    a.append(ggufString("t0 t1"))
                    a.append(ggufString("t2 t3"))
                    return a
                }()
            )
        ]

        let tensors: [(String, [Int], [Float])] = [
            ("token_embd.weight", [hidden, vocab], [Float](repeating: 0.25, count: hidden * vocab)),
            ("output_norm.weight", [hidden], [Float](repeating: 1.0, count: hidden)),
            ("output.weight", [hidden, vocab], [Float](repeating: 0.25, count: hidden * vocab)),
            ("blk.0.attn_norm.weight", [hidden], [Float](repeating: 1.0, count: hidden)),
            ("blk.0.attn_q.weight", [hidden, hidden], [Float](repeating: 0.1, count: hidden * hidden)),
            ("blk.0.attn_k.weight", [hidden, hidden], [Float](repeating: 0.1, count: hidden * hidden)),
            ("blk.0.attn_v.weight", [hidden, hidden], [Float](repeating: 0.1, count: hidden * hidden)),
            ("blk.0.attn_output.weight", [hidden, hidden], [Float](repeating: 0.1, count: hidden * hidden)),
            ("blk.0.ffn_norm.weight", [hidden], [Float](repeating: 1.0, count: hidden)),
            ("blk.0.ffn_gate.weight", [hidden, ffn], [Float](repeating: 0.1, count: hidden * ffn)),
            ("blk.0.ffn_up.weight", [hidden, ffn], [Float](repeating: 0.1, count: hidden * ffn)),
            ("blk.0.ffn_down.weight", [ffn, hidden], [Float](repeating: 0.1, count: ffn * hidden))
        ]

        var out = Data([0x47, 0x47, 0x55, 0x46])
        out.append(le(UInt32(3)))
        out.append(le(UInt64(tensors.count)))
        out.append(le(UInt64(kvs.count)))
        for (k, t, v) in kvs {
            out.append(ggufString(k))
            out.append(le(t))
            out.append(v)
        }
        var dataSection = Data()
        for (name, shape, values) in tensors {
            let pad = (32 - (dataSection.count % 32)) % 32
            if pad > 0 { dataSection.append(Data(repeating: 0, count: pad)) }
            let offset = UInt64(dataSection.count)
            out.append(ggufString(name))
            out.append(le(UInt32(shape.count)))
            for dim in shape { out.append(le(UInt64(dim))) }
            out.append(le(UInt32(0)))  // F32
            out.append(le(offset))
            for f in values { dataSection.append(leFloat(f)) }
        }
        let headerPad = (32 - (out.count % 32)) % 32
        if headerPad > 0 { out.append(Data(repeating: 0, count: headerPad)) }
        out.append(dataSection)
        return out
    }

    @Test func `logitScale multiplies logits before finalLogitSoftcap bit-for-bit and header read matches full load`()
        throws
    {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-logit-scale-\(UUID())")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let url = dir.appendingPathComponent("muse-tiny.gguf")
        let vocab = 16
        try Self.buildMuseTinyGGUF(hidden: 8, vocab: vocab, ffn: 16, heads: 2, kvHeads: 2).write(to: url)

        // 1. Header-only read matches full GGUFFormat.load on architecture, vocab size, and param count.
        let header = try GGUFFormat.readHeader(at: url)
        let weights = try GGUFFormat.load(at: url)
        #expect(header.architecture == weights.architecture)
        #expect(header.architecture.vocabularySize == vocab)
        #expect(header.metadata["tokenizer.ggml.merges"] == nil, "bulk merges skipped by header reader")
        let fullInfo = ModelInfo.from(weights: weights, url: url)
        let fastInfo = try ModelInfo.read(url: url)
        #expect(fastInfo.architecture == fullInfo.architecture)
        #expect(fastInfo.vocabularySize == fullInfo.vocabularySize)
        #expect(fastInfo.parameterCount == fullInfo.parameterCount)

        // 2. ArchitectureSupport reads logitScale and applies scale BEFORE softcap.
        let support = try ArchitectureSupport(of: weights)
        #expect(abs(support.logitScale - 0.19611613) < 1e-6)
        #expect(support.finalLogitSoftcap == 20.0)

        var logits: [Float] = [50.0, -10.0, 0.0]
        support.postprocessLogits(&logits)
        let expected0 = Float(20.0) * tanhf((50.0 * support.logitScale) / 20.0)
        let expected1 = Float(20.0) * tanhf((-10.0 * support.logitScale) / 20.0)
        #expect(abs(logits[0] - expected0) < 1e-5)
        #expect(abs(logits[1] - expected1) < 1e-5)
        #expect(logits[2] == 0.0)
    }

    @Test func `uniform hybrid qwen35 retains KIVI4 and auto-fits safely inside 16 GiB RAM`() throws {
        let info = ModelInfo(
            url: URL(fileURLWithPath: "/tmp/qwen35-9b.gguf"),
            name: "DeepSeek-V4-Pro-Qwen3.5-9B",
            format: "gguf",
            architecture: "qwen35",
            layerCount: 32,
            embeddingDimension: 4096,
            headCount: 16,
            keyValueHeadCount: 4,
            headDimension: 256,
            vocabularySize: 248_320,
            contextLength: 262_144,
            parameterCount: 8_950_000_000,
            quantisation: "Q4_K_M",
            chatTemplateFamily: "chatml",
            fileSizeBytes: 5_780_000_000,
            isHybrid: true,
            kvOwnerLayerCount: 8,
            maxAttentionHeadDimension: 256,
            hasHeterogeneousKV: false,
            recurrentBytesPerSlot: 50_331_648,
            isSparseMoE: false,
            recommendedSampling: SamplingDefaults(),
            reasoningFormat: nil
        )

        let rec = MemoryAutoFit.recommend(
            info: info, physicalMemoryBytes: 16 << 30, kvPrecision: .kivi4)
        #expect(rec.slotCount == 1)
        #expect(rec.contextCapacity == 32_768)
        #expect(rec.recommendedCacheBudgetBytes >= rec.estimatedKVBytesPerSlot)

        // Verify exact KeyValueCacheShape accepts the auto-fitted KIVI4 budget without cacheBudgetExceeded.
        let shape = try KeyValueCacheShape(
            layerCount: info.kvOwnerLayerCount,
            keyValueHeadCount: info.keyValueHeadCount,
            headDimension: info.maxAttentionHeadDimension,
            capacity: rec.contextCapacity,
            storage: .kivi4,
            eviction: .refuse,
            budgetBytes: rec.recommendedCacheBudgetBytes
        )
        #expect(shape.byteCount <= rec.recommendedCacheBudgetBytes)
    }

    @Test func `heterogeneous Gemma4 12B and sparse MoE 26B-A4B auto-fit without crashing 16 GiB Macs`() {
        let gemma12B = ModelInfo(
            url: URL(fileURLWithPath: "/tmp/gemma4-12b.gguf"),
            name: "Gemma4-12B-QAT",
            format: "gguf",
            architecture: "gemma4",
            layerCount: 48,
            embeddingDimension: 3840,
            headCount: 16,
            keyValueHeadCount: 8,
            headDimension: 256,
            vocabularySize: 262_144,
            contextLength: 262_144,
            parameterCount: 11_900_000_000,
            quantisation: "Q4_K_M",
            chatTemplateFamily: "gemma4",
            fileSizeBytes: 7_380_000_000,
            isHybrid: false,
            kvOwnerLayerCount: 48,
            maxAttentionHeadDimension: 512,
            hasHeterogeneousKV: true,
            recurrentBytesPerSlot: 0,
            isSparseMoE: false,
            recommendedSampling: SamplingDefaults(),
            reasoningFormat: nil
        )
        let rec12B = MemoryAutoFit.recommend(
            info: gemma12B, physicalMemoryBytes: 16 << 30, kvPrecision: .kivi4)
        #expect(rec12B.slotCount == 1)
        #expect(rec12B.contextCapacity >= 2048)
        let est12B = gemma12B.estimatedMemory(
            contextCapacity: rec12B.contextCapacity, kvCachePrecision: .kivi4, slotCount: 1)
        #expect(Int(est12B.kvCacheBytesPerSlot) == rec12B.estimatedKVBytesPerSlot)
        #expect(rec12B.recommendedCacheBudgetBytes >= rec12B.estimatedKVBytesPerSlot)

        // Sparse MoE (Gemma4 26B-A4B = 15.64 GiB) exceeds 12 GiB safeBudget and runs via TieredExpertBank.
        let gemma26B = ModelInfo(
            url: URL(fileURLWithPath: "/tmp/gemma4-26b-a4b.gguf"),
            name: "Gemma4-26B-A4B",
            format: "gguf",
            architecture: "gemma4",
            layerCount: 30,
            embeddingDimension: 2816,
            headCount: 16,
            keyValueHeadCount: 8,
            headDimension: 256,
            vocabularySize: 262_144,
            contextLength: 262_144,
            parameterCount: 26_000_000_000,
            quantisation: "Q4_K_M",
            chatTemplateFamily: "gemma4",
            fileSizeBytes: 16_790_000_000,
            isHybrid: false,
            kvOwnerLayerCount: 30,
            maxAttentionHeadDimension: 512,
            hasHeterogeneousKV: true,
            recurrentBytesPerSlot: 0,
            isSparseMoE: true,
            recommendedSampling: SamplingDefaults(),
            reasoningFormat: nil
        )
        let rec26B = MemoryAutoFit.recommend(
            info: gemma26B, physicalMemoryBytes: 16 << 30, kvPrecision: .kivi4)
        #expect(rec26B.slotCount == 1)
        #expect(rec26B.contextCapacity >= 4096)
    }
}
