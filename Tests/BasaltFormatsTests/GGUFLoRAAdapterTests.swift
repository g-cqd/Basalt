import BasaltCore
import BasaltFormats
import Foundation
import Testing

/// GGUF LoRA sidecar loading (`GGUFLoRAAdapter`), mathematical merge accuracy, scale=0 no-op, and rank validation.
@Suite("GGUF LoRA sidecar adapters")
struct GGUFLoRAAdapterTests {
    /// Writes a minimal valid GGUF v3 file containing `alpha` metadata and `(name, dims, f32Values)` tensors.
    private static func writeMinimalGGUF(
        to url: URL, alpha: Float, tensors: [(name: String, dims: [Int], values: [Float])]
    ) throws {
        var out = Data()
        func appendLE<T: FixedWidthInteger>(_ v: T) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { raw in unsafe out.append(contentsOf: raw) }
        }
        func appendString(_ s: String) {
            let utf8 = Array(s.utf8)
            appendLE(UInt64(utf8.count))
            out.append(contentsOf: utf8)
        }
        // Header: magic "GGUF", version 3, tensorCount, metadataCount (1: adapter.lora.alpha)
        out.append(contentsOf: [0x47, 0x47, 0x55, 0x46])
        appendLE(UInt32(3))
        appendLE(UInt64(tensors.count))
        appendLE(UInt64(1))
        // Metadata: adapter.lora.alpha = float32 (GGUF type 6)
        appendString("adapter.lora.alpha")
        appendLE(UInt32(6))
        appendLE(alpha.bitPattern)
        // Tensor descriptors (type 0 = F32, aligned to 32 bytes)
        var offset = 0
        for t in tensors {
            appendString(t.name)
            appendLE(UInt32(t.dims.count))
            for d in t.dims { appendLE(UInt64(d)) }
            appendLE(UInt32(0))  // F32
            appendLE(UInt64(offset))
            let byteLen = t.values.count * 4
            offset = (offset + byteLen + 31) & ~31
        }
        // Pad to 32-byte alignment
        let pad = (32 - (out.count % 32)) % 32
        if pad > 0 { out.append(Data(count: pad)) }
        // Tensor data
        for t in tensors {
            let bytes = t.values.withUnsafeBytes { raw in unsafe Data(raw) }
            out.append(bytes)
            let rem = (32 - (bytes.count % 32)) % 32
            if rem > 0 { out.append(Data(count: rem)) }
        }
        try out.write(to: url)
    }

    @Test func `loads GGUF LoRA sidecar and merges exact low-rank delta into base weights`() throws {
        let modelPath = "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf"
        guard FileManager.default.fileExists(atPath: modelPath) else { return }
        let baseWeights = try GGUFFormat.load(at: URL(fileURLWithPath: modelPath))
        let target = "blk.0.attn_q.weight"
        let baseView = try baseWeights.view(of: target)
        let inCols = baseView.shape.dimensions[0]
        let outRows = baseView.shape.dimensions[1]
        let rank = 2

        let aVals = (0 ..< inCols * rank).map { Float(sin(Double($0) * 0.13)) * 0.1 }
        let bVals = (0 ..< rank * outRows).map { Float(cos(Double($0) * 0.17)) * 0.1 }
        let loraURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-lora-\(UUID().uuidString).gguf")
        defer { try? FileManager.default.removeItem(at: loraURL) }
        try Self.writeMinimalGGUF(
            to: loraURL, alpha: 8.0,
            tensors: [
                ("\(target).lora_a", [inCols, rank], aVals),
                ("\(target).lora_b", [rank, outRows], bVals)
            ])

        let adapter = try GGUFLoRAAdapter.load(at: loraURL)
        #expect(adapter.alpha == 8.0 && adapter.pairs[target]?.rank == rank)

        // scale == 0 is a no-op
        let noop = try adapter.apply(to: baseWeights, scale: 0.0)
        #expect(try noop.view(of: target).quantisation == baseView.quantisation)

        // scale == 0.5 -> effectiveScale = 0.5 * (8 / 2) = 2.0
        let adapted = try adapter.apply(to: baseWeights, scale: 0.5)
        let got = try adapted.view(of: target).materialisedFloat32()
        let baseF32 = try baseView.materialisedFloat32()
        var maxErr: Float = 0
        for row in 0 ..< outRows {
            for col in 0 ..< inCols {
                var expected = baseF32[row * inCols + col]
                for k in 0 ..< rank {
                    expected += 2.0 * bVals[row * rank + k] * aVals[k * inCols + col]
                }
                maxErr = Swift.max(maxErr, abs(got[row * inCols + col] - expected))
            }
        }
        #expect(maxErr < 2e-3, "merged LoRA maxErr=\(maxErr)")
        // Untouched tensor stays identical to base
        let other = "blk.0.attn_k.weight"
        #expect(try adapted.view(of: other).bytes == baseWeights.view(of: other).bytes)

        // Spec parser handles both bare paths and path:scale
        let p1 = GGUFLoRAAdapter.parseSpec("/tmp/a.gguf")
        let p2 = GGUFLoRAAdapter.parseSpec("/tmp/a.gguf:0.75")
        #expect(p1.scale == 1.0 && p2.url.path == "/tmp/a.gguf" && p2.scale == 0.75)
    }

    @Test func `rejects LoRA sidecar with mismatched lora_a and lora_b rank`() throws {
        let loraURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-lora-bad-\(UUID().uuidString).gguf")
        defer { try? FileManager.default.removeItem(at: loraURL) }
        try Self.writeMinimalGGUF(
            to: loraURL, alpha: 4.0,
            tensors: [
                ("blk.0.attn_q.weight.lora_a", [8, 2], [Float](repeating: 0, count: 16)),
                ("blk.0.attn_q.weight.lora_b", [3, 8], [Float](repeating: 0, count: 24))
            ])
        #expect(throws: EngineError.self) {
            _ = try GGUFLoRAAdapter.load(at: loraURL)
        }
    }
}
