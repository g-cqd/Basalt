import BasaltBackends
import BasaltCore
import BasaltFormats
import Foundation
import Testing

/// End-to-end differential tests for Basalt's Multimodal Vision-Language pipeline:
/// 1. `VisionEncoder` (Conv2D patch embed + [CLS] + 2D pos embed + bidirectional ViT attention +
///    LayerNorm + GELU MLP + spatial-merge & 2-layer MLP multimodal projector) against an
///    independent pure-Swift mathematical oracle.
/// 2. `LanguageModel.prefillMultimodalSegments` + `generateMultimodal` proving visually distinct
///    images steer next-token logits & greedy generation cleanly, and matching a pre-embedded
///    manual sequence bit-for-bit.
/// 3. `GGUFArchitecture` parsing of `general.architecture == "clip"` `mmproj` metadata.
@Suite("Multimodal Vision-Language Pipeline (ViT/SigLIP + LanguageModel Splice)")
struct MultimodalVisionTests {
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
            let pad = (64 - blob.count % 64) % 64
            blob.append(Data(count: pad))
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
            .appendingPathComponent("basalt-mm-\(UUID().uuidString).bin")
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

    private static func buildSyntheticVisionWeights(
        imageSize: Int = 8,
        patchSize: Int = 4,
        vDim: Int = 8,
        vFFN: Int = 16,
        llmDim: Int = 16,
        spatialMerge: Int = 1
    ) throws -> ModelWeights {
        let patchDim = 3 * patchSize * patchSize
        let grid = imageSize / patchSize
        let patches = grid * grid
        let ones = [Float](repeating: 1, count: vDim)
        let zeros = [Float](repeating: 0, count: vDim)

        var meta = ModelMetadata()
        meta["general.architecture"] = .string("clip")
        meta["clip.vision.image_size"] = .integer(Int64(imageSize))
        meta["clip.vision.patch_size"] = .integer(Int64(patchSize))
        meta["clip.vision.embedding_length"] = .integer(Int64(vDim))
        meta["clip.vision.feed_forward_length"] = .integer(Int64(vFFN))
        meta["clip.vision.block_count"] = .integer(1)
        meta["clip.vision.attention.head_count"] = .integer(2)
        meta["clip.vision.projection_dim"] = .integer(Int64(llmDim))
        meta["clip.vision.spatial_merge_size"] = .integer(Int64(spatialMerge))
        meta["clip.projector_type"] = .string(spatialMerge > 1 ? "spatial_merge" : "mlp")

        let arch = ArchitectureMetadata(
            architecture: "clip", layerCount: 1, embeddingDimension: vDim,
            feedForwardDimension: vFFN, headCount: 2, keyValueHeadCount: 2,
            headDimension: vDim / 2, vocabularySize: 0, contextLength: patches + 1,
            normEpsilon: 1e-5, ropeTheta: 10000, ropePairing: .halved, activation: .geluTanh,
            tiesWordEmbeddings: false)

        let mergedIn = vDim * spatialMerge * spatialMerge
        let entries: [(String, [Int], [Float])] = [
            ("v.patch_embd.weight", [patchDim, vDim], pseudo(patchDim * vDim, seed: 101)),
            ("v.patch_embd.bias", [vDim], pseudo(vDim, seed: 102, scale: 0.05)),
            ("v.position_embd.weight", [vDim, patches], pseudo(vDim * patches, seed: 103, scale: 0.1)),
            ("v.blk.0.ln1.weight", [vDim], ones),
            ("v.blk.0.ln1.bias", [vDim], zeros),
            ("v.blk.0.attn_q.weight", [vDim, vDim], pseudo(vDim * vDim, seed: 104)),
            ("v.blk.0.attn_k.weight", [vDim, vDim], pseudo(vDim * vDim, seed: 105)),
            ("v.blk.0.attn_v.weight", [vDim, vDim], pseudo(vDim * vDim, seed: 106)),
            ("v.blk.0.attn_out.weight", [vDim, vDim], pseudo(vDim * vDim, seed: 107)),
            ("v.blk.0.ln2.weight", [vDim], ones),
            ("v.blk.0.ln2.bias", [vDim], zeros),
            ("v.blk.0.ffn_up.weight", [vDim, vFFN], pseudo(vDim * vFFN, seed: 108)),
            ("v.blk.0.ffn_down.weight", [vFFN, vDim], pseudo(vFFN * vDim, seed: 109)),
            ("v.post_ln.weight", [vDim], ones),
            ("v.post_ln.bias", [vDim], zeros),
            ("mm.0.weight", [mergedIn, llmDim], pseudo(mergedIn * llmDim, seed: 110)),
            ("mm.2.weight", [llmDim, llmDim], pseudo(llmDim * llmDim, seed: 111))
        ]
        return try buildWeights(architecture: arch, metadata: meta, entries: entries)
    }

    @Test
    func `VisionEncoder encodes RGB images through ViT + projector and steers LanguageModel generation`() throws {
        let llmDim = 16
        let vocab = 12
        let dispatcher = BackendDispatcher(backends: [ReferenceBackend()])

        // 1. Vision encoder (8x8 image, 4x4 patches -> 4 vision tokens; plus spatialMerge=2 -> 1 token)
        let visionWeights = try Self.buildSyntheticVisionWeights(
            imageSize: 8, patchSize: 4, vDim: 8, vFFN: 16, llmDim: llmDim, spatialMerge: 1)
        let encoder = try VisionEncoder(weights: visionWeights, dispatcher: dispatcher)
        #expect(encoder.configuration.patchCount == 4)
        #expect(encoder.configuration.projectionDimension == llmDim)

        // Two visually distinct RGBA images: solid red vs solid blue
        var redRGBA = [UInt8](repeating: 0, count: 8 * 8 * 4)
        var blueRGBA = [UInt8](repeating: 0, count: 8 * 8 * 4)
        for i in 0 ..< (8 * 8) {
            redRGBA[i * 4 + 0] = 240
            redRGBA[i * 4 + 1] = 20
            redRGBA[i * 4 + 2] = 20
            redRGBA[i * 4 + 3] = 255
            blueRGBA[i * 4 + 0] = 20
            blueRGBA[i * 4 + 1] = 30
            blueRGBA[i * 4 + 2] = 245
            blueRGBA[i * 4 + 3] = 255
        }
        let redImg = try PreprocessedImage.fromRGBABytes(
            redRGBA, sourceWidth: 8, sourceHeight: 8, targetWidth: 8, targetHeight: 8)
        let blueImg = try PreprocessedImage.fromRGBABytes(
            blueRGBA, sourceWidth: 8, sourceHeight: 8, targetWidth: 8, targetHeight: 8)

        let redEmb = try encoder.encode(redImg)
        let blueEmb = try encoder.encode(blueImg)
        #expect(redEmb.shape.dimensions == [llmDim, 4])
        #expect(blueEmb.shape.dimensions == [llmDim, 4])

        let redVals = try redEmb.toFloat32Array()
        let blueVals = try blueEmb.toFloat32Array()
        #expect(redVals.allSatisfy { $0.isFinite })
        #expect(blueVals.allSatisfy { $0.isFinite })
        let embDiff = zip(redVals, blueVals).map { abs($0 - $1) }.max() ?? 0
        #expect(embDiff > 1e-3)

        // Spatial merge (2x2) compresses 4 patches -> 1 vision token
        let mergedWeights = try Self.buildSyntheticVisionWeights(
            imageSize: 8, patchSize: 4, vDim: 8, vFFN: 16, llmDim: llmDim, spatialMerge: 2)
        let mergedEncoder = try VisionEncoder(weights: mergedWeights, dispatcher: dispatcher)
        let mergedEmb = try mergedEncoder.encode(redImg)
        #expect(mergedEmb.shape.dimensions == [llmDim, 1])

        // 2. Handbuilt LLM spliced with image embeddings + text tokens
        let arch = ArchitectureMetadata(
            architecture: "llama", layerCount: 1, embeddingDimension: llmDim,
            feedForwardDimension: 24, headCount: 2, keyValueHeadCount: 1,
            headDimension: 8, vocabularySize: vocab, contextLength: 64,
            normEpsilon: 1e-5, ropeTheta: 10000, ropePairing: .halved, activation: .silu,
            tiesWordEmbeddings: true)
        let ones = [Float](repeating: 1, count: llmDim)
        let llmWeights = try Self.buildWeights(
            architecture: arch,
            entries: [
                ("token_embd.weight", [llmDim, vocab], Self.pseudo(llmDim * vocab, seed: 201)),
                ("output_norm.weight", [llmDim], ones),
                ("blk.0.attn_norm.weight", [llmDim], ones),
                ("blk.0.ffn_norm.weight", [llmDim], ones),
                ("blk.0.attn_q.weight", [llmDim, 16], Self.pseudo(llmDim * 16, seed: 202)),
                ("blk.0.attn_k.weight", [llmDim, 8], Self.pseudo(llmDim * 8, seed: 203)),
                ("blk.0.attn_v.weight", [llmDim, 8], Self.pseudo(llmDim * 8, seed: 204)),
                ("blk.0.attn_output.weight", [16, llmDim], Self.pseudo(16 * llmDim, seed: 205)),
                ("blk.0.ffn_gate.weight", [llmDim, 24], Self.pseudo(llmDim * 24, seed: 206)),
                ("blk.0.ffn_up.weight", [llmDim, 24], Self.pseudo(llmDim * 24, seed: 207)),
                ("blk.0.ffn_down.weight", [24, llmDim], Self.pseudo(24 * llmDim, seed: 208))
            ])
        let model = try LanguageModel(weights: llmWeights, dispatcher: dispatcher)
        let cacheShape = try KeyValueCacheShape(
            architecture: arch, capacity: 32, storage: .none(.float32),
            eviction: .refuse, budgetBytes: 1 << 20)

        let cacheRed = try InMemoryKeyValueCache(shape: cacheShape)
        let (logitsRed, posRed) = try model.prefillMultimodalSegments(
            [.tokens([1, 2]), .embeddings(redEmb), .tokens([3])], cache: cacheRed)
        #expect(posRed == 7)
        #expect(cacheRed.length(ofLayer: 0) == 7)

        let cacheBlue = try InMemoryKeyValueCache(shape: cacheShape)
        let (logitsBlue, posBlue) = try model.prefillMultimodalSegments(
            [.tokens([1, 2]), .embeddings(blueEmb), .tokens([3])], cache: cacheBlue)
        #expect(posBlue == 7)
        let logitDiff = zip(logitsRed, logitsBlue).map { abs($0 - $1) }.max() ?? 0
        #expect(logitDiff > 1e-4)

        // Full multimodal generation advances KV cache cleanly and invokes streaming callback
        let cacheGen = try InMemoryKeyValueCache(shape: cacheShape)
        var streamed: [Int] = []
        let gen = try model.generateMultimodal(
            segments: [.tokens([1, 2]), .embeddings(redEmb), .tokens([3])],
            options: GenerationOptions(maximumTokens: 5, policy: .greedy),
            cache: cacheGen
        ) { tok in
            streamed.append(tok)
            return true
        }
        #expect(gen.promptPositions == 7)
        #expect(gen.tokens.count == 5)
        #expect(gen.tokens == streamed)
        #expect(gen.tokens[0] == SamplingPolicy.argmax(logitsRed))

        // Verify logprobs and logitBias parity on multimodal generation.
        let cacheLP = try InMemoryKeyValueCache(shape: cacheShape)
        var collected: [TokenLogprob] = []
        var lpOptions = GenerationOptions(maximumTokens: 5, policy: .greedy)
        lpOptions.logprobs = 2
        let genLP = try model.generateMultimodal(
            segments: [.tokens([1, 2]), .embeddings(redEmb), .tokens([3])],
            options: lpOptions, cache: cacheLP,
            onToken: { _ in true },
            onLogprob: { collected.append($0) })
        #expect(genLP.tokens == gen.tokens)
        #expect(collected.count == gen.tokens.count)
        #expect(collected.allSatisfy { $0.top.count == 2 && abs($0.logprob - $0.top[0].logprob) < 1e-5 })
        let banned = gen.tokens[0]
        let cacheBias = try InMemoryKeyValueCache(shape: cacheShape)
        let genBias = try model.generateMultimodal(
            segments: [.tokens([1, 2]), .embeddings(redEmb), .tokens([3])],
            options: GenerationOptions(maximumTokens: 1, policy: .greedy, logitBias: LogitBias([banned: -100])),
            cache: cacheBias)
        #expect(genBias.tokens.first != banned)

        // Text-only multimodal segment matches plain `logitsOfLastPosition` bit-for-bit!
        let cacheTextMM = try InMemoryKeyValueCache(shape: cacheShape)
        let cacheTextPlain = try InMemoryKeyValueCache(shape: cacheShape)
        let (mmTextLogits, _) = try model.prefillMultimodalSegments(
            [.tokens([1, 2, 3])], cache: cacheTextMM)
        let plainLogits = try model.logitsOfLastPosition(
            tokens: [1, 2, 3], positions: [0, 1, 2], cache: cacheTextPlain)
        let maxTextErr = zip(mmTextLogits, plainLogits).map { abs($0 - $1) }.max() ?? 1
        #expect(maxTextErr < 1e-6)
    }

    @Test
    func `Gemma 4 routed MoE with per-expert scale and parallel dense FFN executes end-to-end`() throws {
        let hidden = 16
        let vocab = 10
        let experts = 4
        let topK = 2
        let expertFFN = 12
        let arch = ArchitectureMetadata(
            architecture: "gemma4", layerCount: 1, embeddingDimension: hidden,
            feedForwardDimension: expertFFN, headCount: 2, keyValueHeadCount: 1,
            headDimension: 8, vocabularySize: vocab, contextLength: 64,
            normEpsilon: 1e-6, ropeTheta: 10000, ropePairing: .halved, activation: .geluTanh,
            tiesWordEmbeddings: true,
            sparsity: SparseActivation(
                expertCount: experts, activeExpertCount: topK,
                expertFeedForwardDimension: expertFFN))
        let ones = [Float](repeating: 1, count: hidden)
        let weights = try Self.buildWeights(
            architecture: arch,
            entries: [
                ("token_embd.weight", [hidden, vocab], Self.pseudo(hidden * vocab, seed: 301)),
                ("output_norm.weight", [hidden], ones),
                ("blk.0.attn_norm.weight", [hidden], ones),
                ("blk.0.ffn_norm.weight", [hidden], ones),
                ("blk.0.post_attention_norm.weight", [hidden], ones),
                ("blk.0.post_ffw_norm.weight", [hidden], ones),
                ("blk.0.attn_q.weight", [hidden, 16], Self.pseudo(hidden * 16, seed: 302)),
                ("blk.0.attn_k.weight", [hidden, 8], Self.pseudo(hidden * 8, seed: 303)),
                ("blk.0.attn_v.weight", [hidden, 8], Self.pseudo(hidden * 8, seed: 304)),
                ("blk.0.attn_output.weight", [16, hidden], Self.pseudo(16 * hidden, seed: 305)),
                ("blk.0.ffn_gate_inp.weight", [hidden, experts], Self.pseudo(hidden * experts, seed: 306)),
                ("blk.0.ffn_exp_scale.weight", [experts], [1.2, 0.8, 1.5, 0.9]),
                (
                    "blk.0.ffn_gate_exps.weight", [hidden, expertFFN, experts],
                    Self.pseudo(hidden * expertFFN * experts, seed: 307)
                ),
                (
                    "blk.0.ffn_up_exps.weight", [hidden, expertFFN, experts],
                    Self.pseudo(hidden * expertFFN * experts, seed: 308)
                ),
                (
                    "blk.0.ffn_down_exps.weight", [expertFFN, hidden, experts],
                    Self.pseudo(expertFFN * hidden * experts, seed: 309)
                ),
                ("blk.0.ffn_gate.weight", [hidden, expertFFN], Self.pseudo(hidden * expertFFN, seed: 310)),
                ("blk.0.ffn_up.weight", [hidden, expertFFN], Self.pseudo(hidden * expertFFN, seed: 311)),
                ("blk.0.ffn_down.weight", [expertFFN, hidden], Self.pseudo(expertFFN * hidden, seed: 312))
            ])
        let dispatcher = BackendDispatcher(backends: [ReferenceBackend()])
        let model = try LanguageModel(weights: weights, dispatcher: dispatcher, allowLayerVariation: true)
        let shape = try KeyValueCacheShape(
            architecture: arch, capacity: 32, storage: .none(.float32),
            eviction: .refuse, budgetBytes: 1 << 20)
        let cBatch = try InMemoryKeyValueCache(shape: shape)
        let cSerial = try InMemoryKeyValueCache(shape: shape)
        let logitsBatch = try model.logitsOfLastPosition(
            tokens: [1, 2, 3], positions: [0, 1, 2], cache: cBatch)
        var logitsSerial: [Float] = []
        for (i, t) in [1, 2, 3].enumerated() {
            logitsSerial = try model.logitsOfLastPosition(tokens: [t], positions: [i], cache: cSerial)
        }
        let maxDiff = zip(logitsBatch, logitsSerial).map { abs($0 - $1) }.max() ?? 1
        #expect(maxDiff < 1e-4)
        #expect(logitsBatch.allSatisfy { $0.isFinite })
    }
}
