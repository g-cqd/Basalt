import BasaltBackends
import BasaltCore
import BasaltFormats
import BasaltMetal
import Foundation
import Testing

@Suite("Nanbeige4.3 looped transformer & DFlash layer-input taps")
struct NanbeigeLoopedTests {
    private static func syntheticNanbeige(
        physicalLayers: Int = 2,
        loops: Int = 2,
        skipLoopFinalNorm: Bool = false,
        quant: QuantisationScheme = .none(.float32)
    ) throws -> (weights: ModelWeights, tempURL: URL) {
        let dim = 32
        let ff = 64
        let heads = 4
        let kvHeads = 2
        let headDim = 8
        let vocab = 48
        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-nanbeige-\(UUID().uuidString).bin")

        func encode(_ floats: [Float], as scheme: QuantisationScheme) -> Data {
            switch scheme {
                case .none(.bfloat16):
                    var out = Data(capacity: floats.count * 2)
                    for f in floats {
                        let bits = UInt16(truncatingIfNeeded: f.bitPattern >> 16)
                        out.append(UInt8(truncatingIfNeeded: bits))
                        out.append(UInt8(truncatingIfNeeded: bits >> 8))
                    }
                    return out
                default:
                    return floats.withUnsafeBytes { raw in unsafe Data(raw) }
            }
        }
        var blob = Data()
        func append(_ count: Int, seed: Int, scheme: QuantisationScheme = .none(.float32)) -> Int {
            // 16-byte align for Metal zero-copy bytesNoCopy
            let pad = (16 - (blob.count & 15)) & 15
            if pad > 0 { blob.append(Data(count: pad)) }
            let off = blob.count
            let vals: [Float] =
                if seed == 0 {
                    [Float](repeating: 1.0, count: count)
                } else {
                    (0 ..< count).map { Float(sin(Double($0 * 11 + seed) * 0.23)) * 0.2 }
                }
            blob.append(encode(vals, as: scheme))
            return off
        }

        var specs: [(name: String, shape: [Int], quant: QuantisationScheme, offset: Int)] = []
        specs.append(("token_embd.weight", [dim, vocab], quant, append(dim * vocab, seed: 1, scheme: quant)))
        specs.append(("output_norm.weight", [dim], .none(.float32), append(dim, seed: 2)))
        specs.append(("output.weight", [dim, vocab], quant, append(dim * vocab, seed: 3, scheme: quant)))
        for l in 0 ..< physicalLayers {
            let s = 10 + l * 20
            specs.append(("blk.\(l).attn_norm.weight", [dim], .none(.float32), append(dim, seed: s + 1)))
            specs.append(
                (
                    "blk.\(l).attn_q.weight", [dim, heads * headDim], quant,
                    append(dim * heads * headDim, seed: s + 2, scheme: quant)
                ))
            specs.append(
                (
                    "blk.\(l).attn_k.weight", [dim, kvHeads * headDim], quant,
                    append(dim * kvHeads * headDim, seed: s + 3, scheme: quant)
                ))
            specs.append(
                (
                    "blk.\(l).attn_v.weight", [dim, kvHeads * headDim], quant,
                    append(dim * kvHeads * headDim, seed: s + 4, scheme: quant)
                ))
            specs.append(
                (
                    "blk.\(l).attn_output.weight", [heads * headDim, dim], quant,
                    append(heads * headDim * dim, seed: s + 5, scheme: quant)
                ))
            specs.append(("blk.\(l).ffn_norm.weight", [dim], .none(.float32), append(dim, seed: s + 6)))
            specs.append(("blk.\(l).ffn_gate.weight", [dim, ff], quant, append(dim * ff, seed: s + 7, scheme: quant)))
            specs.append(("blk.\(l).ffn_up.weight", [dim, ff], quant, append(dim * ff, seed: s + 8, scheme: quant)))
            specs.append(("blk.\(l).ffn_down.weight", [ff, dim], quant, append(ff * dim, seed: s + 9, scheme: quant)))
        }
        try blob.write(to: tempURL)
        let file = try MappedFile(contentsOf: tempURL)
        let placements = try specs.map { sp in
            TensorPlacement(
                descriptor: try TensorDescriptor(
                    name: sp.name, shape: TensorShape(sp.shape), quantisation: sp.quant, dataOffset: sp.offset),
                file: file, baseOffset: 0)
        }
        let arch = ArchitectureMetadata(
            architecture: "nanbeige",
            layerCount: physicalLayers * loops,
            embeddingDimension: dim,
            feedForwardDimension: ff,
            headCount: heads,
            keyValueHeadCount: kvHeads,
            headDimension: headDim,
            vocabularySize: vocab,
            contextLength: 128,
            normEpsilon: 1e-5,
            ropeTheta: 120_000_000,
            ropePairing: .interleaved,
            activation: .silu,
            tiesWordEmbeddings: false,
            loopCount: loops,
            skipLoopFinalNorm: skipLoopFinalNorm)
        let weights = ModelWeights(
            format: "gguf", sourcePath: tempURL.path, architecture: arch,
            tokenizer: .absent, metadata: ModelMetadata(), placements: placements)
        return (weights, tempURL)
    }

    @Test func `looped Nanbeige compiled Metal decode, prefill, and layer-input taps match eager CPU oracle`()
        async throws
    {
        guard let metal = MetalFixtures.backend() else { return }
        for (skipNorm, quant) in [
            (false, QuantisationScheme.none(.float32)), (false, .none(.bfloat16)), (true, .none(.float32))
        ] {
            let (weights, tempURL) = try Self.syntheticNanbeige(
                physicalLayers: 2, loops: 2, skipLoopFinalNorm: skipNorm, quant: quant)
            defer { try? FileManager.default.removeItem(at: tempURL) }

            #expect(weights.architecture.layerCount == 4)
            #expect(weights.architecture.physicalLayerCount == 2)
            #expect(weights.architecture.appliesLoopBoundaryNorm(afterLogicalLayer: 1) == !skipNorm)
            #expect(!weights.architecture.appliesLoopBoundaryNorm(afterLogicalLayer: 3))

            let refModel = try LanguageModel(
                weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend()]))
            let metalBase = try LanguageModel(
                weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend(), metal]))

            let shape = try KeyValueCacheShape(
                layerCount: 4, keyValueHeadCount: 2, headDimension: 8, capacity: 32,
                storage: .none(.float32), eviction: .slidingWindow, budgetBytes: 1 << 24)
            let refCache = try InMemoryKeyValueCache(shape: shape)
            let metalCache = try MetalKeyValueCache(shape: shape, on: metal)
            let decCache = try MetalKeyValueCache(shape: shape, on: metal)

            let taps = [1, 3]
            let (withDecode, decErr) = await metalBase.preparingDecode(over: decCache)
            #expect(withDecode.compiledDecoder != nil, "compiledDecode failed: \(decErr ?? "")")
            let (withPrefill, preErr) = await withDecode.preparingPrefill(
                widths: [4], over: metalCache, captureLayerInputs: taps)
            #expect(withPrefill.compiledPrefills[4] != nil, "compiledPrefill failed: \(preErr)")

            let prompt = [3, 11, 25, 7]
            let pos = [0, 1, 2, 3]
            let (refLogits, refTaps) = try refModel.forwardWithLayerInputs(
                tokens: prompt, positions: pos, cache: refCache, captureLayerInputs: taps)
            let (gpuLogits, gpuTaps) = try withPrefill.forwardWithLayerInputs(
                tokens: prompt, positions: pos, cache: metalCache, captureLayerInputs: taps)

            let refArr = try refLogits.toFloat32Array()
            let gpuArr = try gpuLogits.toFloat32Array()
            #expect(refArr.count == gpuArr.count)
            var maxDiff: Float = 0
            for i in refArr.indices { maxDiff = max(maxDiff, abs(refArr[i] - gpuArr[i])) }
            #expect(maxDiff < 1e-3, "prefill logits diff=\(maxDiff) skipNorm=\(skipNorm) quant=\(quant)")

            // Captured target layer inputs (for DFlash2) match CPU oracle on both loops!
            for t in taps {
                let rt = try #require(refTaps[t]).toFloat32Array()
                let gt = try #require(gpuTaps[t]).toFloat32Array()
                #expect(rt.count == gt.count)
                var tapDiff: Float = 0
                for i in rt.indices { tapDiff = max(tapDiff, abs(rt[i] - gt[i])) }
                #expect(tapDiff < 1e-3, "tap \(t) diff=\(tapDiff)")
            }

            // Step-by-step compiled Metal single-token decode matches multi-token prefill!
            var lastDec: [Float] = []
            for p in 0 ..< prompt.count {
                lastDec = try withPrefill.logitsOfLastPosition(tokens: [prompt[p]], positions: [p], cache: decCache)
            }
            let vocab = weights.architecture.vocabularySize
            let lastRef = Array(refArr[(prompt.count - 1) * vocab ..< prompt.count * vocab])
            var decDiff: Float = 0
            for i in 0 ..< vocab { decDiff = max(decDiff, abs(lastDec[i] - lastRef[i])) }
            #expect(decDiff < 1e-3, "compiled decode diff=\(decDiff)")
        }
    }
}
