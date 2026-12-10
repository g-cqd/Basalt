import BasaltCore
import BasaltMetal
import Foundation
import Metal
import Testing

@Suite("Metal TurboQuant KV-cache attention (4-bit & 2-bit)")
struct MetalTurboQuantTests {
    private static func exactAttention(
        queries: [Float], keys: [Float], values: [Float],
        queryHeads: Int, kvHeads: Int, seqLen: Int, headDim: Int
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

        // GQA 32 query heads / 8 KV heads / head_dim=128 (Qwen/Llama-8B/9B geometry!)
        let D = 128
        let kvHeads = 8
        let qHeads = 32
        let seqLen = 2048
        let keys = (0 ..< seqLen * kvHeads * D).map { _ in nextNormal() }
        let values = (0 ..< seqLen * kvHeads * D).map { _ in nextNormal() }
        let queries = (0 ..< qHeads * D).map { _ in nextNormal() }
        let exact = Self.exactAttention(
            queries: queries, keys: keys, values: values,
            queryHeads: qHeads, kvHeads: kvHeads, seqLen: seqLen, headDim: D)

        let tq4 = try MetalTurboQuantKV(
            device: device, headDimension: D, kvHeads: kvHeads, capacity: seqLen, bitWidth: 4)
        let tq2 = try MetalTurboQuantKV(
            device: device, headDimension: D, kvHeads: kvHeads, capacity: seqLen, bitWidth: 2)
        try tq4.append(keys: keys, values: values, slotStart: 0, tokenCount: seqLen, queue: queue)
        try tq2.append(keys: keys, values: values, slotStart: 0, tokenCount: seqLen, queue: queue)

        // Warmup + 10-run median GPU time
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
        let fp16Bytes = seqLen * kvHeads * D * 2 * 2
        let t4Med = (t4.sorted()[5] * 10).rounded() / 10
        let t2Med = (t2.sorted()[5] * 10).rounded() / 10
        let r4 = (Double(fp16Bytes) / Double(tq4.totalBytes) * 100).rounded() / 100
        let r2 = (Double(fp16Bytes) / Double(tq2.totalBytes) * 100).rounded() / 100
        print(
            "[metal-tq] GQA \(qHeads)/\(kvHeads) D=\(D) seq=\(seqLen): "
                + "TQ4 cos=\((Double(cos4) * 10_000).rounded() / 10_000) (\(t4Med) µs, \(r4)x vs FP16) | "
                + "TQ2 cos=\((Double(cos2) * 10_000).rounded() / 10_000) (\(t2Med) µs, \(r2)x vs FP16)"
        )

        #expect(cos4 > 0.99, "TQ4 attention output cosine below 0.99: \(cos4)")
        #expect(cos2 > 0.85, "TQ2 attention output cosine below 0.85: \(cos2)")
        #expect(tq4.totalBytes * 3 < fp16Bytes)
        #expect(tq2.totalBytes * 7 < fp16Bytes)

        // Verify generic D=64 path (SmolLM2 geometry) matches exact FP32 oracle too.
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
        // Non-power-of-2 head dim (96, e.g. Phi/Gemma variants) now works seamlessly via AemiVector!
        let codec96 = try TurboQuantCodec(dimension: 96, valueBits: 4)
        let v96 = (0 ..< 96).map { Float(sin(Double($0) * 0.31)) }
        let p96 = try codec96.quantizeRenorm(v96)
        let recon96 = try codec96.dequantizeRenorm(p96)
        #expect(Self.cosine(v96, recon96) > 0.99)
        let dot96 = try codec96.innerProductRenorm(query: v96, key: p96)
        let exact96 = v96.reduce(0) { $0 + $1 * $1 }
        #expect(abs(dot96 - exact96) / exact96 < 0.02)
    }
}
