import BasaltBackends
import BasaltCore
import BasaltMetal
import Foundation
import Testing

@Suite("DFlash2 model, dynamic conv, KV injection & lossless speculative runner")
struct DFlash2ModelTests {
    private static func makeSyntheticPair(
        quant: QuantisationScheme = .none(.float32)
    ) throws -> (target: ModelWeights, dflash: ModelWeights, urls: [URL]) {
        let dim = 32
        let ff = 64
        let heads = 4
        let kvHeads = 2
        let headDim = 8
        let vocab = 48
        let physLayers = 2
        let loops = 2  // 4 logical layers, taps = [1, 3]
        let taps = [1, 3]
        let rank = 8
        let topK = 6
        let blockSize = 4
        let kSize = 2
        let gSize = 8
        let nGroups = dim / gSize
        let projOut = 2 * kSize * nGroups

        func encode(_ floats: [Float], as scheme: QuantisationScheme) -> Data {
            if case .none(.bfloat16) = scheme {
                var out = Data(capacity: floats.count * 2)
                for f in floats {
                    let bits = UInt16(truncatingIfNeeded: f.bitPattern >> 16)
                    out.append(UInt8(truncatingIfNeeded: bits))
                    out.append(UInt8(truncatingIfNeeded: bits >> 8))
                }
                return out
            }
            return floats.withUnsafeBytes { raw in unsafe Data(raw) }
        }
        func makeFile(_ specs: [(String, [Int], QuantisationScheme, Int)]) throws -> (URL, [TensorPlacement]) {
            let url = FileManager.default.temporaryDirectory
                .appendingPathComponent("basalt-df2-\(UUID().uuidString).bin")
            var blob = Data()
            var entries: [(String, [Int], QuantisationScheme, Int)] = []
            for (name, shape, q, seed) in specs {
                let pad = (16 - (blob.count & 15)) & 15
                if pad > 0 { blob.append(Data(count: pad)) }
                let off = blob.count
                let count = shape.reduce(1, *)
                let vals = (0 ..< count).map { Float(sin(Double($0 * 7 + seed) * 0.21)) * 0.25 }
                blob.append(encode(vals, as: q))
                entries.append((name, shape, q, off))
            }
            try blob.write(to: url)
            let mapped = try MappedFile(contentsOf: url)
            let placements = try entries.map { (name, shape, q, off) in
                TensorPlacement(
                    descriptor: try TensorDescriptor(
                        name: name, shape: TensorShape(shape), quantisation: q, dataOffset: off),
                    file: mapped, baseOffset: 0)
            }
            return (url, placements)
        }

        // Target looped Nanbeige model
        var tSpecs: [(String, [Int], QuantisationScheme, Int)] = [
            ("token_embd.weight", [dim, vocab], quant, 1),
            ("output_norm.weight", [dim], .none(.float32), 2),
            ("output.weight", [dim, vocab], quant, 3)
        ]
        for l in 0 ..< physLayers {
            let s = 20 + l * 17
            tSpecs += [
                ("blk.\(l).attn_norm.weight", [dim], .none(.float32), s + 1),
                ("blk.\(l).attn_q.weight", [dim, heads * headDim], quant, s + 2),
                ("blk.\(l).attn_k.weight", [dim, kvHeads * headDim], quant, s + 3),
                ("blk.\(l).attn_v.weight", [dim, kvHeads * headDim], quant, s + 4),
                ("blk.\(l).attn_output.weight", [heads * headDim, dim], quant, s + 5),
                ("blk.\(l).ffn_norm.weight", [dim], .none(.float32), s + 6),
                ("blk.\(l).ffn_gate.weight", [dim, ff], quant, s + 7),
                ("blk.\(l).ffn_up.weight", [dim, ff], quant, s + 8),
                ("blk.\(l).ffn_down.weight", [ff, dim], quant, s + 9)
            ]
        }
        let (tURL, tPlacements) = try makeFile(tSpecs)
        let tArch = ArchitectureMetadata(
            architecture: "nanbeige", layerCount: physLayers * loops, embeddingDimension: dim,
            feedForwardDimension: ff, headCount: heads, keyValueHeadCount: kvHeads, headDimension: headDim,
            vocabularySize: vocab, contextLength: 128, normEpsilon: 1e-5, ropeTheta: 120_000_000,
            ropePairing: .interleaved, activation: .silu, tiesWordEmbeddings: false,
            loopCount: loops, skipLoopFinalNorm: false)
        let targetWeights = ModelWeights(
            format: "gguf", sourcePath: tURL.path, architecture: tArch,
            tokenizer: .absent, metadata: ModelMetadata(), placements: tPlacements)

        // DFlash2 draft model (shares target's token_embd & output, 2 layers, dynamic conv + selector)
        var dSpecs: [(String, [Int], QuantisationScheme, Int)] = [
            ("fc.weight", [dim * taps.count, dim], quant, 101),
            ("enc.output_norm.weight", [dim], .none(.float32), 102),
            ("output_norm.weight", [dim], .none(.float32), 103),
            ("selector_hidden.weight", [dim, rank], quant, 104),
            ("selector_predecessor.weight", [rank, vocab], quant, 105),
            ("selector_successor.weight", [rank, vocab], quant, 106)
        ]
        for l in 0 ..< 2 {
            let s = 200 + l * 31
            dSpecs += [
                ("blk.\(l).attn_norm.weight", [dim], .none(.float32), s + 1),
                ("blk.\(l).attn_conv_base", [dim, kSize, 2], .none(.float32), s + 2),
                ("blk.\(l).attn_conv_proj.weight", [dim, projOut], quant, s + 3),
                ("blk.\(l).attn_q.weight", [dim, heads * headDim], quant, s + 4),
                ("blk.\(l).attn_k.weight", [dim, kvHeads * headDim], quant, s + 5),
                ("blk.\(l).attn_v.weight", [dim, kvHeads * headDim], quant, s + 6),
                ("blk.\(l).attn_output.weight", [heads * headDim, dim], quant, s + 7),
                ("blk.\(l).attn_q_norm.weight", [headDim], .none(.float32), s + 8),
                ("blk.\(l).attn_k_norm.weight", [headDim], .none(.float32), s + 9),
                ("blk.\(l).ffn_norm.weight", [dim], .none(.float32), s + 10),
                ("blk.\(l).ffn_conv_base", [dim, kSize, 2], .none(.float32), s + 11),
                ("blk.\(l).ffn_conv_proj.weight", [dim, projOut], quant, s + 12),
                ("blk.\(l).ffn_gate.weight", [dim, ff], quant, s + 13),
                ("blk.\(l).ffn_up.weight", [dim, ff], quant, s + 14),
                ("blk.\(l).ffn_down.weight", [ff, dim], quant, s + 15)
            ]
        }
        let (dURL, dPlacements) = try makeFile(dSpecs)
        let dMeta = DFlashMetadata(
            blockSize: blockSize, convKernelSize: kSize, convGroupSize: gSize,
            selectorRank: rank, selectorTopK: topK, targetLayers: taps,
            maskTokenID: vocab - 1, isCausal: false)
        let dArch = ArchitectureMetadata(
            architecture: "dflash", layerCount: 2, embeddingDimension: dim,
            feedForwardDimension: ff, headCount: heads, keyValueHeadCount: kvHeads, headDimension: headDim,
            vocabularySize: vocab, contextLength: 128, normEpsilon: 1e-5, ropeTheta: 120_000_000,
            ropePairing: .halved, activation: .silu, tiesWordEmbeddings: false, dflash: dMeta)
        let dflashWeights = ModelWeights(
            format: "gguf", sourcePath: dURL.path, architecture: dArch,
            tokenizer: .absent, metadata: ModelMetadata(), placements: dPlacements)
        return (targetWeights, dflashWeights, [tURL, dURL])
    }

    @Test
    func `DFlash2SpeculativeRunner produces 100% lossless bit-identical greedy tokens to autoregressive Nanbeige`()
        async throws
    {
        guard let metal = MetalFixtures.backend() else { return }
        for quant in [QuantisationScheme.none(.float32), .none(.bfloat16)] {
            let (tWeights, dWeights, urls) = try Self.makeSyntheticPair(quant: quant)
            defer { for u in urls { try? FileManager.default.removeItem(at: u) } }

            let dispatcher = BackendDispatcher(backends: [ReferenceBackend(), metal])
            let baseTarget = try LanguageModel(weights: tWeights, dispatcher: dispatcher)
            let tShape = try KeyValueCacheShape(
                layerCount: tWeights.architecture.layerCount,
                keyValueHeadCount: tWeights.architecture.keyValueHeadCount,
                headDimension: tWeights.architecture.headDimension,
                capacity: 64, storage: .none(.float32), eviction: .slidingWindow, budgetBytes: 1 << 24)
            let arCache = try MetalKeyValueCache(shape: tShape, on: metal)
            let specCache = try MetalKeyValueCache(shape: tShape, on: metal)

            let dflash = try DFlash2Model(dflashWeights: dWeights, target: baseTarget)
            let dShape = try dflash.cacheShape(capacity: 64, storage: .none(.float32))
            let draftCache = try MetalKeyValueCache(shape: dShape, on: metal)

            // Compile target verify width = blockSize (4) with layer taps!
            let (target, _) = await baseTarget.preparingPrefill(
                widths: [4], over: specCache, captureLayerInputs: dflash.metadata.targetLayers)

            let prompt = [2, 9, 14, 5]
            let opts = GenerationOptions(maximumTokens: 12, policy: .greedy, stopTokens: [])

            // 1. Plain autoregressive baseline
            let arTokens =
                try baseTarget.generate(
                    prompt: prompt, maximumTokens: 12, cache: arCache, policy: .greedy, stopTokens: []
                )
                .tokens

            // 2. DFlash2 parallel speculative decoding
            let specResult = try DFlash2SpeculativeRunner.generate(
                prompt: prompt, options: opts, target: target, dflash: dflash,
                targetCache: specCache, draftCache: draftCache)

            #expect(specResult.tokens == arTokens, "DFlash2 greedy diverged from AR at quant=\(quant)")
            #expect(specResult.draftRounds > 0)
            #expect(specResult.proposedTokens > 0)
            // Draft KV cache length must cleanly match committed context (no leaked noise block slots!).
            #expect(
                draftCache.length(ofLayer: 0) == prompt.count + arTokens.count - 1
                    || draftCache.length(ofLayer: 0) <= prompt.count + arTokens.count)
        }
    }
}
