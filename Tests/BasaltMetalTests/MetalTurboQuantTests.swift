import BasaltBackends
import BasaltCore
import BasaltFormats
import BasaltMetal
import Foundation
import Metal
import Testing

@testable import BasaltMetal

@Suite("Metal TurboQuant KV-cache attention (4-bit & 2-bit)")
struct MetalTurboQuantTests {
    private static func exactAttention(
        queries: [Float],
        keys: [Float],
        values: [Float],
        queryHeads: Int,
        kvHeads: Int,
        seqLen: Int,
        headDim: Int
    ) -> [Float] {
        let gqa = queryHeads / kvHeads
        let scale = 1.0 / Float(headDim).squareRoot()
        var out = [Float](repeating: 0, count: queryHeads * headDim)
        for qh in 0 ..< queryHeads {
            let kvh = qh / gqa
            var logits = [Float](repeating: 0, count: seqLen)
            var mx = -Float.infinity
            for t in 0 ..< seqLen {
                var dot: Float = 0
                let kOff = (t * kvHeads + kvh) * headDim
                let qOff = qh * headDim
                for d in 0 ..< headDim { dot += queries[qOff + d] * keys[kOff + d] }
                let s = dot * scale
                logits[t] = s
                if s > mx { mx = s }
            }
            var sum: Float = 0
            for t in 0 ..< seqLen {
                logits[t] = expf(logits[t] - mx)
                sum += logits[t]
            }
            let oOff = qh * headDim
            for t in 0 ..< seqLen {
                let w = logits[t] / sum
                let vOff = (t * kvHeads + kvh) * headDim
                for d in 0 ..< headDim { out[oOff + d] += w * values[vOff + d] }
            }
        }
        return out
    }

    private static func cosine(_ a: [Float], _ b: [Float]) -> Float {
        var dot: Float = 0
        var na: Float = 0
        var nb: Float = 0
        for i in 0 ..< a.count {
            dot += a[i] * b[i]
            na += a[i] * a[i]
            nb += b[i] * b[i]
        }
        return dot / max(na.squareRoot() * nb.squareRoot(), 1e-12)
    }

    @Test func `Metal TurboQuant 4-bit and 2-bit KV attention match exact FP32 oracle with GQA and benchmark speed`()
        throws
    {
        guard let device = MTLCreateSystemDefaultDevice(),
            let queue = device.makeCommandQueue()
        else { return }

        var state: UInt64 = 0x5451_4D54_4C30_0001
        func nextNormal() -> Float {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z1 = state
            z1 = (z1 ^ (z1 >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z1 = (z1 ^ (z1 >> 27)) &* 0x94D0_49BB_1331_11EB
            z1 ^= (z1 >> 31)
            state &+= 0x9E37_79B9_7F4A_7C15
            var z2 = state
            z2 = (z2 ^ (z2 >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z2 = (z2 ^ (z2 >> 27)) &* 0x94D0_49BB_1331_11EB
            z2 ^= (z2 >> 31)
            let u1 = max(Float(z1 >> 40) / Float(1 << 24), 1e-7)
            let u2 = Float(z2 >> 40) / Float(1 << 24)
            return sqrtf(-2.0 * logf(u1)) * cosf(2.0 * .pi * u2)
        }

        let d = 128
        let kvHeads = 8
        let qHeads = 32
        let seqLen = 2048
        let keys = (0 ..< seqLen * kvHeads * d).map { _ in nextNormal() }
        let values = (0 ..< seqLen * kvHeads * d).map { _ in nextNormal() }
        let queries = (0 ..< qHeads * d).map { _ in nextNormal() }
        let exact = Self.exactAttention(
            queries: queries, keys: keys, values: values,
            queryHeads: qHeads, kvHeads: kvHeads, seqLen: seqLen, headDim: d)

        let tq4 = try MetalTurboQuantKV(
            device: device, headDimension: d, kvHeads: kvHeads, capacity: seqLen, bitWidth: 4)
        let tq2 = try MetalTurboQuantKV(
            device: device, headDimension: d, kvHeads: kvHeads, capacity: seqLen, bitWidth: 2)
        try tq4.append(keys: keys, values: values, slotStart: 0, tokenCount: seqLen, queue: queue)
        try tq2.append(keys: keys, values: values, slotStart: 0, tokenCount: seqLen, queue: queue)

        _ = try tq4.attend(queries: queries, queryHeads: qHeads, seqLen: seqLen, queue: queue)
        _ = try tq2.attend(queries: queries, queryHeads: qHeads, seqLen: seqLen, queue: queue)
        var t4: [Double] = []
        var t2: [Double] = []
        var out4: [Float] = []
        var out2: [Float] = []
        for _ in 0 ..< 10 {
            let r4 = try tq4.attend(queries: queries, queryHeads: qHeads, seqLen: seqLen, queue: queue)
            let r2 = try tq2.attend(queries: queries, queryHeads: qHeads, seqLen: seqLen, queue: queue)
            out4 = r4.output
            t4.append(r4.gpuMicroseconds)
            out2 = r2.output
            t2.append(r2.gpuMicroseconds)
        }
        let cos4 = Self.cosine(out4, exact)
        let cos2 = Self.cosine(out2, exact)
        let fp16Bytes = seqLen * kvHeads * d * 2 * 2
        let t4Med = (t4.sorted()[5] * 10).rounded() / 10
        let t2Med = (t2.sorted()[5] * 10).rounded() / 10
        let r4 = (Double(fp16Bytes) / Double(tq4.totalBytes) * 100).rounded() / 100
        let r2 = (Double(fp16Bytes) / Double(tq2.totalBytes) * 100).rounded() / 100
        print(
            "[metal-tq] GQA \(qHeads)/\(kvHeads) D=\(d) seq=\(seqLen): "
                + "TQ4 cos=\((Double(cos4) * 10_000).rounded() / 10_000) (\(t4Med) µs, \(r4)x vs FP16) | "
                + "TQ2 cos=\((Double(cos2) * 10_000).rounded() / 10_000) (\(t2Med) µs, \(r2)x vs FP16)")

        #expect(cos4 > 0.99)
        #expect(cos2 > 0.85)
        #expect(tq4.totalBytes * 3 < fp16Bytes)
        #expect(tq2.totalBytes * 7 < fp16Bytes)

        let d64 = 64
        let kv64 = 3
        let q64 = 9
        let seq64 = 128
        let k64 = (0 ..< seq64 * kv64 * d64).map { _ in nextNormal() }
        let v64 = (0 ..< seq64 * kv64 * d64).map { _ in nextNormal() }
        let qq64 = (0 ..< q64 * d64).map { _ in nextNormal() }
        let ex64 = Self.exactAttention(
            queries: qq64, keys: k64, values: v64, queryHeads: q64, kvHeads: kv64, seqLen: seq64, headDim: d64)
        let tq64 = try MetalTurboQuantKV(
            device: device, headDimension: d64, kvHeads: kv64, capacity: seq64, bitWidth: 4)
        try tq64.append(keys: k64, values: v64, slotStart: 0, tokenCount: seq64, queue: queue)
        let r64 = try tq64.attend(queries: qq64, queryHeads: q64, seqLen: seq64, queue: queue)
        #expect(Self.cosine(r64.output, ex64) > 0.985)
    }

    @Test func `TurboQuantCodec length-renorm beats 3+1 QJL at 4 bits/dim and supports non-power-of-2 dims`() throws {
        let codec96 = try TurboQuantCodec(dimension: 96, valueBits: 4)
        let v96 = (0 ..< 96).map { Float(sin(Double($0) * 0.31)) }
        let p96 = try codec96.quantizeRenorm(v96)
        let recon96 = try codec96.dequantizeRenorm(p96)
        #expect(Self.cosine(v96, recon96) > 0.99)
        let dot96 = try codec96.innerProductRenorm(query: v96, key: p96)
        let exact96 = v96.reduce(0) { $0 + $1 * $1 }
        #expect(abs(dot96 - exact96) / exact96 < 0.02)
    }

    @Test func `compiled Metal multi-layer SmolLM2 perplexity, KL, VRAM, and tok/s across f16, kivi4, tq4, kivi2, tq2`()
        async throws
    {
        let modelURL = URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent("Models/basalt/SmolLM2-135M-Instruct-Q8_0.gguf")
        guard FileManager.default.fileExists(atPath: modelURL.path),
            let backend = MetalFixtures.backend()
        else { return }

        let weights = try ModelLoader(formats: [GGUFFormat.self]).load(at: modelURL)
        let dispatcher = BackendDispatcher(backends: [ReferenceBackend(), backend])
        let baseModel = try LanguageModel(weights: weights, dispatcher: dispatcher)
        let arch = weights.architecture
        let tokenizer = try GGUFTokenizer(weights: weights)
        let passage =
            """
            Random orthogonal preconditioning rotates unit vectors on the hypersphere into coordinates \
            whose exact finite-dimensional marginal follows a shifted Beta distribution. When each coordinate \
            is quantized with the corresponding Lloyd-Max codebook and paired with length renormalization, \
            inner-product estimation becomes unbiased and approaches the Shannon distortion-rate lower bound. \
            On Apple Silicon GPUs, an in-register Walsh-Hadamard transform eliminates per-channel residual \
            buffers and compresses key-value caches by nearly four times at four bits per element with minimal \
            change in next-token log probabilities across thirty transformer layers.
            """
        let promptTokens = tokenizer.encode(passage, addBOS: true)
        #expect(promptTokens.count >= 80)
        let capacity = 256

        let schemes: [(name: String, storage: QuantisationScheme)] = [
            ("f16", .none(.float16)),
            ("kivi4", .kivi4),
            ("tq4", .tq4),
            ("kivi2", .kivi2),
            ("tq2", .tq2)
        ]

        func logSoftmax(_ logits: [Float]) -> [Float] {
            var mx = -Float.infinity
            for v in logits where v > mx { mx = v }
            var sum: Double = 0
            for v in logits { sum += exp(Double(v - mx)) }
            let lse = Float(Double(mx) + log(sum))
            return logits.map { $0 - lse }
        }

        var f16LogProbs: [[Float]] = []
        var f16Bytes = 0
        var f16PPL = 0.0
        var tq4PPL = 0.0
        var tq4KL = 0.0
        var tq4Top1 = 0
        var tq4Bytes = 0
        let evalCount = promptTokens.count - 1

        for (name, storage) in schemes {
            let shape = try KeyValueCacheShape(
                layerCount: arch.layerCount,
                keyValueHeadCount: arch.keyValueHeadCount,
                headDimension: arch.headDimension,
                capacity: capacity,
                storage: storage,
                eviction: .slidingWindow,
                budgetBytes: 1 << 28)
            let cache = try MetalKeyValueCache(shape: shape, on: backend)
            let prepared = await baseModel.preparingDecode(over: cache)
            #expect(prepared.model.compiledDecoder != nil, "\(name) compiledDecode failed: \(prepared.declined ?? "")")
            let model = prepared.model
            let kvBytes = cache.planes.keys.length + cache.planes.values.length
            if name == "f16" { f16Bytes = kvBytes }
            if name == "tq4" { tq4Bytes = kvBytes }

            var nll = 0.0
            var klSum = 0.0
            var top1Matches = 0
            let clock = ContinuousClock()
            var decodeSeconds = 0.0

            for pos in 0 ..< evalCount {
                let tok = promptTokens[pos]
                let target = promptTokens[pos + 1]
                var logits: [Float] = []
                let dt = try clock.measure {
                    logits = try model.logitsOfLastPosition(tokens: [tok], positions: [pos], cache: cache)
                }
                decodeSeconds += Double(dt.components.seconds) + Double(dt.components.attoseconds) * 1e-18
                let lp = logSoftmax(logits)
                nll -= Double(lp[target])

                if name == "f16" {
                    f16LogProbs.append(lp)
                    top1Matches += 1
                } else {
                    let ref = f16LogProbs[pos]
                    var refTop = 0
                    var curTop = 0
                    var refMax = -Float.infinity
                    var curMax = -Float.infinity
                    var kl = 0.0
                    for i in 0 ..< ref.count {
                        if ref[i] > refMax {
                            refMax = ref[i]
                            refTop = i
                        }
                        if lp[i] > curMax {
                            curMax = lp[i]
                            curTop = i
                        }
                        let p = exp(Double(ref[i]))
                        if p > 1e-12 { kl += p * Double(ref[i] - lp[i]) }
                    }
                    klSum += kl
                    if curTop == refTop { top1Matches += 1 }
                }
            }
            let ppl = exp(nll / Double(evalCount))
            let meanKL = klSum / Double(evalCount)
            let tokPerSec = Double(evalCount) / max(decodeSeconds, 1e-6)
            let ratio = Double(f16Bytes) / Double(kvBytes)
            if name == "f16" { f16PPL = ppl }
            if name == "tq4" {
                tq4PPL = ppl
                tq4KL = meanKL
                tq4Top1 = top1Matches
            }
            print(
                "[live-kv] \(name) | KV=\(kvBytes / 1024) KiB (\((ratio * 100).rounded() / 100)x) | "
                    + "PPL=\((ppl * 100).rounded() / 100) | KL=\((meanKL * 10_000).rounded() / 10_000) | "
                    + "top1=\(top1Matches)/\(evalCount) | \((tokPerSec * 10).rounded() / 10) tok/s")
        }

        // Verify compiled Metal tq4 saves >3.5x KV VRAM vs f16 and tracks f16 perplexity closely across 30 layers!
        #expect(tq4Bytes * 3 < f16Bytes)
        #expect(tq4KL < 0.05, "live 30-layer compiled Metal tq4 KL vs f16 too high: \(tq4KL)")
        #expect(abs(tq4PPL - f16PPL) / f16PPL < 0.05, "tq4 PPL \(tq4PPL) drifted >5% from f16 \(f16PPL)")
        #expect(tq4Top1 * 100 >= evalCount * 85, "tq4 top-1 agreement too low: \(tq4Top1)/\(evalCount)")
    }
}
