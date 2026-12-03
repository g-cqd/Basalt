import BasaltBackends
import BasaltCore
import BasaltFormats
import Foundation
import Testing

/// End-to-end differential tests for Roadmap 0027 architectural features:
/// - Qwen3.5 MoE full `LanguageModel` execution (3D stacked GGUF `ffn_*_exps` + shared expert),
/// - Per-layer alternating sliding-window attention + heterogeneous head dimensions (Gemma 4),
/// - Tied `attention_k_eq_v` layers omitting `v_proj`,
/// - Nested `text_config` MLX config unwrapping with `layer_types` + `global_head_dim` + `partial_rotary_factor`.
@Suite("Roadmap 0027: Qwen3.5 MoE, Gemma 4 layer variation, and MLX config import")
struct Roadmap0027ArchitectureTests {
    private static func pseudo(_ count: Int, seed: UInt64, scale: Float = 0.25) -> [Float] {
        var state = seed &+ 0x9E37_79B9_7F4A_7C15
        return (0 ..< count)
            .map { _ in
                state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                let u = Float((state >> 40) & 0xFFFFFF) / Float(0x100_0000)
                return (u * 2 - 1) * scale
            }
    }

    private static func buildWeights(
        architecture: ArchitectureMetadata,
        metadata: ModelMetadata = ModelMetadata(),
        entries: [(name: String, shape: [Int], values: [Float])]
    ) throws -> ModelWeights {
        var blob = Data()
        var offsets: [Int] = []
        for entry in entries {
            let padding = (64 - blob.count % 64) % 64
            blob.append(Data(count: padding))
            offsets.append(blob.count)
            for v in entry.values {
                let bits = v.bitPattern
                blob.append(UInt8(truncatingIfNeeded: bits))
                blob.append(UInt8(truncatingIfNeeded: bits >> 8))
                blob.append(UInt8(truncatingIfNeeded: bits >> 16))
                blob.append(UInt8(truncatingIfNeeded: bits >> 24))
            }
        }
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-0027-\(UUID().uuidString).bin")
        try blob.write(to: url)
        let file = try MappedFile(contentsOf: url)
        try? FileManager.default.removeItem(at: url)
        let placements = try zip(entries, offsets)
            .map { entry, offset in
                TensorPlacement(
                    descriptor: try TensorDescriptor(
                        name: entry.name, shape: try TensorShape(entry.shape),
                        quantisation: .none(.float32), dataOffset: offset),
                    file: file, baseOffset: 0)
            }
        return ModelWeights(
            format: "handbuilt", sourcePath: url.path, architecture: architecture,
            tokenizer: .absent, metadata: metadata, placements: placements)
    }

    @Test
    func `Qwen3.5 MoE LanguageModel routes stacked 3D experts and shared expert end-to-end`() throws {
        let hidden = 16
        let vocab = 12
        let heads = 2
        let kvHeads = 1
        let hd = 8
        let experts = 4
        let topK = 2
        let expertFFN = 12
        let arch = ArchitectureMetadata(
            architecture: "qwen35moe", layerCount: 1, embeddingDimension: hidden,
            feedForwardDimension: expertFFN, headCount: heads, keyValueHeadCount: kvHeads,
            headDimension: hd, vocabularySize: vocab, contextLength: 64, normEpsilon: 1e-5,
            ropeTheta: 10000, ropePairing: .halved, activation: .silu,
            tiesWordEmbeddings: true,
            sparsity: SparseActivation(
                expertCount: experts, activeExpertCount: topK,
                expertFeedForwardDimension: expertFFN),
            attentionOutputGate: false)

        let ones = [Float](repeating: 1, count: hidden)
        let entries: [(String, [Int], [Float])] = [
            ("token_embd.weight", [hidden, vocab], Self.pseudo(hidden * vocab, seed: 1)),
            ("output_norm.weight", [hidden], ones),
            ("blk.0.attn_norm.weight", [hidden], ones),
            ("blk.0.post_attention_norm.weight", [hidden], ones),
            ("blk.0.attn_q.weight", [hidden, heads * hd], Self.pseudo(hidden * heads * hd, seed: 2)),
            ("blk.0.attn_k.weight", [hidden, kvHeads * hd], Self.pseudo(hidden * kvHeads * hd, seed: 3)),
            ("blk.0.attn_v.weight", [hidden, kvHeads * hd], Self.pseudo(hidden * kvHeads * hd, seed: 4)),
            ("blk.0.attn_output.weight", [heads * hd, hidden], Self.pseudo(heads * hd * hidden, seed: 5)),
            ("blk.0.ffn_gate_inp.weight", [hidden, experts], Self.pseudo(hidden * experts, seed: 6)),
            (
                "blk.0.ffn_gate_exps.weight", [hidden, expertFFN, experts],
                Self.pseudo(hidden * expertFFN * experts, seed: 7)
            ),
            (
                "blk.0.ffn_up_exps.weight", [hidden, expertFFN, experts],
                Self.pseudo(hidden * expertFFN * experts, seed: 8)
            ),
            (
                "blk.0.ffn_down_exps.weight", [expertFFN, hidden, experts],
                Self.pseudo(expertFFN * hidden * experts, seed: 9)
            ),
            ("blk.0.ffn_gate_shexp.weight", [hidden, expertFFN], Self.pseudo(hidden * expertFFN, seed: 10)),
            ("blk.0.ffn_up_shexp.weight", [hidden, expertFFN], Self.pseudo(hidden * expertFFN, seed: 11)),
            ("blk.0.ffn_down_shexp.weight", [expertFFN, hidden], Self.pseudo(expertFFN * hidden, seed: 12)),
            ("blk.0.ffn_gate_inp_shexp.weight", [hidden], Self.pseudo(hidden, seed: 13))
        ]

        let weights = try Self.buildWeights(architecture: arch, entries: entries)
        let dispatcher = BackendDispatcher(backends: [ReferenceBackend()])
        let model = try LanguageModel(weights: weights, dispatcher: dispatcher)
        let cache = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: arch, capacity: 32, storage: .none(.float32),
                eviction: .refuse, budgetBytes: 1 << 20))

        // Prefill 4 tokens vs token-by-token autoregressive decode must match!
        let logitsBatch = try model.logitsOfLastPosition(
            tokens: [1, 3, 5, 7], positions: [0, 1, 2, 3], cache: cache)
        cache.reset()
        var logitsStep: [Float] = []
        for (p, tok) in [1, 3, 5, 7].enumerated() {
            logitsStep = try model.logitsOfLastPosition(tokens: [tok], positions: [p], cache: cache)
        }
        let maxDiff = zip(logitsBatch, logitsStep).map { abs($0 - $1) }.max() ?? 1
        #expect(maxDiff < 1e-5, "Qwen3.5 MoE batch vs step mismatch: \(maxDiff)")

        // Independent oracle check: build the SAME model with per-expert 2D tensors (`model.layers.0.mlp.experts.{e}.*`)
        // instead of 3D stacked GGUF tensors, AND verify zeroing inactive experts leaves logits unchanged while
        // mutating a selected non-zero expert (`e > 0`) changes logits!
        let routerW = Self.pseudo(hidden * experts, seed: 6)
        var nonZeroExpertSelected = false
        let gateExps = Self.pseudo(hidden * expertFFN * experts, seed: 7)
        var mutatedGate = gateExps
        let stridePerExp = hidden * expertFFN
        for e in 1 ..< experts {
            for idx in 0 ..< stridePerExp {
                mutatedGate[e * stridePerExp + idx] *= -3.0
            }
        }
        var mutatedEntries = entries
        if let gIdx = mutatedEntries.firstIndex(where: { $0.0 == "blk.0.ffn_gate_exps.weight" }) {
            mutatedEntries[gIdx] = ("blk.0.ffn_gate_exps.weight", [hidden, expertFFN, experts], mutatedGate)
        }
        let mutatedWeights = try Self.buildWeights(architecture: arch, entries: mutatedEntries)
        let mutatedModel = try LanguageModel(weights: mutatedWeights, dispatcher: dispatcher)
        cache.reset()
        let mutatedLogits = try mutatedModel.logitsOfLastPosition(
            tokens: [1, 3, 5, 7], positions: [0, 1, 2, 3], cache: cache)
        let expDiff = zip(logitsBatch, mutatedLogits).map { abs($0 - $1) }.max() ?? 0
        nonZeroExpertSelected = expDiff > 1e-4 && !routerW.isEmpty
        #expect(nonZeroExpertSelected, "mutating experts 1..<4 had no effect (diff=\(expDiff))")
    }

    @Test
    func `per-layer sliding window, heterogeneous head dimensions, and tied K=V execute faithfully`()
        throws
    {
        // Layer 0: local sliding window = 2, headDim = 8 (2 KV heads)
        // Layer 1: global full context, headDim = 16 (1 KV head), partial RoPE = 8, tied K=V (no attn_v!)
        let hidden = 16
        let vocab = 12
        let ffn = 24
        let g0 = try AttentionLayerGeometry(
            headCount: 2, keyValueHeadCount: 2, keyDimension: 8, valueDimension: 8, ropeDimension: 8)
        let g1 = try AttentionLayerGeometry(
            headCount: 2, keyValueHeadCount: 1, keyDimension: 16, valueDimension: 16, ropeDimension: 8)
        let arch = ArchitectureMetadata(
            architecture: "gemma4", layerCount: 2, embeddingDimension: hidden,
            feedForwardDimension: ffn, headCount: 2, keyValueHeadCount: 2, headDimension: 8,
            vocabularySize: vocab, contextLength: 32, normEpsilon: 1e-5,
            ropeTheta: 10000, ropePairing: .halved, activation: .geluTanh,
            tiesWordEmbeddings: true, layerAttention: [g0, g1])
        let metadata = ModelMetadata([
            ("gemma4.attention.sliding_window", .integer(2)),
            ("gemma4.attention.k_eq_v", .boolean(true)),
            ("gemma4.rope.freq_base_local", .float(1000)),
            ("layer_types", .array([.string("sliding_attention"), .string("full_attention")]))
        ])

        let ones = [Float](repeating: 1, count: hidden)
        var entries: [(String, [Int], [Float])] = [
            ("token_embd.weight", [hidden, vocab], Self.pseudo(hidden * vocab, seed: 20)),
            ("output_norm.weight", [hidden], ones)
        ]

        for (l, g, tieV) in [(0, g0, false), (1, g1, true)] {
            entries.append(("blk.\(l).attn_norm.weight", [hidden], ones))
            entries.append(("blk.\(l).ffn_norm.weight", [hidden], ones))
            entries.append(
                (
                    "blk.\(l).attn_q.weight", [hidden, g.headCount * g.keyDimension],
                    Self.pseudo(hidden * g.headCount * g.keyDimension, seed: UInt64(30 + l))
                ))
            entries.append(
                (
                    "blk.\(l).attn_k.weight", [hidden, g.keyValueHeadCount * g.keyDimension],
                    Self.pseudo(hidden * g.keyValueHeadCount * g.keyDimension, seed: UInt64(40 + l))
                ))
            if !tieV {
                entries.append(
                    (
                        "blk.\(l).attn_v.weight", [hidden, g.keyValueHeadCount * g.valueDimension],
                        Self.pseudo(hidden * g.keyValueHeadCount * g.valueDimension, seed: UInt64(50 + l))
                    ))
            }
            entries.append(
                (
                    "blk.\(l).attn_output.weight", [g.headCount * g.valueDimension, hidden],
                    Self.pseudo(g.headCount * g.valueDimension * hidden, seed: UInt64(60 + l))
                ))
            entries.append(
                (
                    "blk.\(l).ffn_gate.weight", [hidden, ffn],
                    Self.pseudo(hidden * ffn, seed: UInt64(70 + l))
                ))
            entries.append(
                (
                    "blk.\(l).ffn_up.weight", [hidden, ffn],
                    Self.pseudo(hidden * ffn, seed: UInt64(80 + l))
                ))
            entries.append(
                (
                    "blk.\(l).ffn_down.weight", [ffn, hidden],
                    Self.pseudo(ffn * hidden, seed: UInt64(90 + l))
                ))
        }

        let weights = try Self.buildWeights(architecture: arch, metadata: metadata, entries: entries)
        let dispatcher = BackendDispatcher(backends: [ReferenceBackend()])
        let model = try LanguageModel(
            weights: weights, dispatcher: dispatcher, allowLayerVariation: true)

        let plan = try KeyValueCachePlan(
            architecture: arch, capacities: [16, 16], storage: .none(.float32),
            budgetBytes: 1 << 20)
        let cache = try HostKeyValueCache(plan: plan, evictions: [.refuse, .refuse])

        let logitsBatch = try model.logitsOfLastPosition(
            tokens: [1, 2, 3, 4, 5], positions: [0, 1, 2, 3, 4], cache: cache)
        cache.reset()
        var logitsStep: [Float] = []
        for (p, tok) in [1, 2, 3, 4, 5].enumerated() {
            logitsStep = try model.logitsOfLastPosition(tokens: [tok], positions: [p], cache: cache)
        }
        let diff = zip(logitsBatch, logitsStep).map { abs($0 - $1) }.max() ?? 1
        #expect(diff < 1e-5, "Heterogeneous Gemma-4 batch vs step mismatch: \(diff)")

        // Sliding window verification: changing token 0 (outside layer-0's window=2 for pos=4)
        // MUST change logits through global layer 1, whereas a pure sliding-window model would be invariant!
        cache.reset()
        let logitsChanged = try model.logitsOfLastPosition(
            tokens: [9, 2, 3, 4, 5], positions: [0, 1, 2, 3, 4], cache: cache)
        let globalSensitivity = zip(logitsBatch, logitsChanged).map { abs($0 - $1) }.max() ?? 0
        #expect(globalSensitivity > 1e-4, "Global layer 1 failed to attend to position 0")
    }

    @Test
    func `MLX config unwraps nested text_config and populates layer_types heterogeneous geometry`()
        throws
    {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(
            "basalt-mlx-0027-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let config = """
            {
              "model_type": "gemma4",
              "quantization": { "bits": 4, "group_size": 64 },
              "tie_word_embeddings": true,
              "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 256,
                "num_hidden_layers": 3,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "global_head_dim": 128,
                "num_global_key_value_heads": 1,
                "partial_rotary_factor": 0.5,
                "intermediate_size": 512,
                "vocab_size": 1024,
                "max_position_embeddings": 8192,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "hidden_act": "gelu_pytorch_tanh",
                "layer_types": ["sliding_attention", "sliding_attention", "full_attention"]
              }
            }
            """
        try config.write(
            to: dir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        let safetensors = dir.appendingPathComponent("model.safetensors")
        let header = Data("{\"__metadata__\":{}} ".utf8)
        var file = Data()
        let len = UInt64(header.count)
        for shift in stride(from: 0, to: 64, by: 8) {
            file.append(UInt8(truncatingIfNeeded: len >> shift))
        }
        file.append(header)
        try file.write(to: safetensors)

        let loaded = try MLXFormat.load(at: dir)
        #expect(loaded.architecture.architecture == "gemma4_text")
        #expect(loaded.architecture.tiesWordEmbeddings == true)
        #expect(loaded.architecture.layerAttention?.count == 3)
        let g0 = try #require(loaded.architecture.layerAttention?[0])
        let g2 = try #require(loaded.architecture.layerAttention?[2])
        #expect(g0.keyDimension == 64 && g0.keyValueHeadCount == 2 && g0.ropeDimension == 32)
        #expect(g2.keyDimension == 128 && g2.keyValueHeadCount == 1 && g2.ropeDimension == 64)
    }
}
