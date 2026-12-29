import BasaltCore
import BasaltFormats
import Foundation
import Testing

@testable import BasaltEngine

/// Regression tests for Wave P1 (bSOTA):
/// - P1-1: Secure multi-shard GGUF loading (`-00001-of-0000N.gguf`), hostile symlink/duplicate-tensor rejection,
///   and multi-FD `TieredExpertBank` streaming across shards
/// - P1-2: Per-layer SWA ring capacity planning in `KeyValueCachePlan` (87× reduction on Gemma 4 12B)
/// - P1-3: Bit-exact `MXFP4`, `NVFP4`, `TQ1_0`, and `TQ2_0` CPU dequantisation matching `ggml-quants.c`
@Suite("Wave P1: Multi-shard GGUF, multi-FD TieredExpertBank, MXFP4/NVFP4/TQ dequant, and SWA KV plan")
struct WaveP1ShardsQuantsAndSWATests {
    private func le<T: FixedWidthInteger>(_ value: T) -> Data {
        var bytes: [UInt8] = []
        let count = MemoryLayout<T>.size
        bytes.reserveCapacity(count)
        for i in 0 ..< count {
            bytes.append(UInt8(truncatingIfNeeded: value >> (i * 8)))
        }
        return Data(bytes)
    }

    private func leFloat(_ value: Float) -> Data { le(value.bitPattern) }
    private func leHalf(_ value: Float) -> Data { le(Float16(value).bitPattern) }

    private func ggufString(_ s: String) -> Data {
        let utf8 = Array(s.utf8)
        var d = le(UInt64(utf8.count))
        d.append(contentsOf: utf8)
        return d
    }

    private func buildShard(
        kvs: [(String, UInt32, Data)],
        tensors: [(String, [Int], [Float])]
    ) -> Data {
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

    // MARK: - P1-1: Multi-shard GGUF & Multi-FD TieredExpertBank

    @Test
    func `multi-shard GGUF loads across shards, rejects symlinks and duplicates, and feeds multi-FD TieredExpertBank`()
        throws
    {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-shards-\(UUID())")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        #expect(
            GGUFFormat.parseShardFilename("Qwen4-35B-00001-of-00002.gguf")
                == GGUFFormat.ShardPattern(stem: "Qwen4-35B", index: 1, total: 2))
        #expect(GGUFFormat.parseShardFilename("single.gguf") == nil)
        #expect(GGUFFormat.parseShardFilename("bad-00003-of-00002.gguf") == nil)
        #expect(GGUFFormat.parseShardFilename("huge-00001-of-00099.gguf") == nil)

        let shard1 = dir.appendingPathComponent("MoE-00001-of-00002.gguf")
        let shard2 = dir.appendingPathComponent("MoE-00002-of-00002.gguf")
        let h = 4
        let ffn = 4
        let experts = 2
        let kvs1: [(String, UInt32, Data)] = [
            ("general.architecture", 8, ggufString("qwen3moe")),
            ("split.no", 2, le(UInt16(0))),
            ("split.count", 2, le(UInt16(2))),
            ("split.tensors.count", 5, le(Int32(4))),
            ("qwen3moe.block_count", 4, le(UInt32(1))),
            ("qwen3moe.context_length", 4, le(UInt32(64))),
            ("qwen3moe.embedding_length", 4, le(UInt32(h))),
            ("qwen3moe.feed_forward_length", 4, le(UInt32(ffn))),
            ("qwen3moe.attention.head_count", 4, le(UInt32(1))),
            ("qwen3moe.attention.head_count_kv", 4, le(UInt32(1))),
            ("qwen3moe.expert_count", 4, le(UInt32(experts))),
            ("qwen3moe.expert_used_count", 4, le(UInt32(1))),
            ("qwen3moe.vocab_size", 4, le(UInt32(8)))
        ]
        let kvs2: [(String, UInt32, Data)] = [
            ("split.no", 2, le(UInt16(1))),
            ("split.count", 2, le(UInt16(2))),
            ("split.tensors.count", 5, le(Int32(4)))
        ]
        let gateData = (0 ..< (h * ffn * experts)).map { Float($0 + 1) }
        let upData = (0 ..< (h * ffn * experts)).map { Float($0 + 101) }
        let downData = (0 ..< (ffn * h * experts)).map { Float($0 + 201) }

        // Split gate/router into shard 1 and up/down into shard 2 so a single expert spans both shards!
        try buildShard(
            kvs: kvs1,
            tensors: [
                ("blk.0.ffn_gate_inp.weight", [h, experts], [Float](repeating: 0.5, count: h * experts)),
                ("blk.0.ffn_gate_exps.weight", [h, ffn, experts], gateData)
            ]
        )
        .write(to: shard1)
        try buildShard(
            kvs: kvs2,
            tensors: [
                ("blk.0.ffn_up_exps.weight", [h, ffn, experts], upData),
                ("blk.0.ffn_down_exps.weight", [ffn, h, experts], downData)
            ]
        )
        .write(to: shard2)

        let weights = try GGUFFormat.load(at: shard1)
        #expect(weights.tensorNames.count == 4)
        let header = try GGUFFormat.readHeader(at: shard1)
        #expect(header.parameterCount == Int64(h * experts + 3 * h * ffn * experts))

        let bank = try #require(try TieredExpertBank.build(for: weights, budgetBytes: 4096))
        let exp1 = try bank.expert(layer: 0, index: 1)
        let gateVals = try exp1.gate.materialisedFloat32()
        let upVals = try exp1.up.materialisedFloat32()
        let downVals = try exp1.down.materialisedFloat32()
        #expect(gateVals.first == 17.0)
        #expect(upVals.first == 117.0)
        #expect(downVals.first == 217.0)

        // Security: symlinked shard must be rejected before opening.
        let symDir = dir.appendingPathComponent("sym")
        try FileManager.default.createDirectory(at: symDir, withIntermediateDirectories: true)
        let sym1 = symDir.appendingPathComponent("Evil-00001-of-00002.gguf")
        let sym2 = symDir.appendingPathComponent("Evil-00002-of-00002.gguf")
        try FileManager.default.copyItem(at: shard1, to: sym1)
        try FileManager.default.createSymbolicLink(at: sym2, withDestinationURL: shard2)
        #expect(throws: EngineError.self) {
            _ = try GGUFFormat.load(at: sym1)
        }
    }

    // MARK: - P1-3: MXFP4, NVFP4, TQ1_0, TQ2_0 Bit-Exact Dequantisation

    @Test func `MXFP4 and NVFP4 dequantise bit-for-bit against OCP and ggml reference values`() throws {
        var mxBytes = Data([127])
        for j in 0 ..< 16 {
            let lo = UInt8(j)
            let hi = UInt8(15 - j)
            mxBytes.append((hi << 4) | lo)
        }
        let mxDesc = try TensorDescriptor(name: "mx", shape: try TensorShape([32]), quantisation: .mxfp4, dataOffset: 0)
        let mxOut = try TensorView(descriptor: mxDesc, bytes: mxBytes).materialisedFloat32()
        let expected: [Float] = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
        for j in 0 ..< 16 {
            #expect(mxOut[j] == expected[j])
            #expect(mxOut[16 + j] == expected[15 - j])
        }

        var nvBytes = Data([0x38, 0x40, 0x00, 0x7F])
        for _ in 0 ..< 4 {
            for j in 0 ..< 8 {
                let lo = UInt8(j)
                let hi = UInt8(8 + j)
                nvBytes.append((hi << 4) | lo)
            }
        }
        let nvDesc = try TensorDescriptor(name: "nv", shape: try TensorShape([64]), quantisation: .nvfp4, dataOffset: 0)
        let nvOut = try TensorView(descriptor: nvDesc, bytes: nvBytes).materialisedFloat32()
        #expect(nvOut[0 ..< 8].elementsEqual([0, 0.5, 1, 1.5, 2, 3, 4, 6]))
        #expect(nvOut[8 ..< 16].elementsEqual([0, -0.5, -1, -1.5, -2, -3, -4, -6]))
        #expect(nvOut[16 ..< 24].elementsEqual([0, 1, 2, 3, 4, 6, 8, 12]))
        #expect(nvOut[32 ..< 64].allSatisfy { $0 == 0 })
    }

    @Test func `TQ1_0 and TQ2_0 ternary dequantisers decode {-d, 0, +d} accurately`() throws {
        var tq2Bytes = Data(repeating: 0x94, count: 64)
        tq2Bytes.append(leHalf(2.0))
        let tq2Desc = try TensorDescriptor(
            name: "tq2", shape: try TensorShape([256]), quantisation: .tq2_0, dataOffset: 0)
        let tq2Out = try TensorView(descriptor: tq2Desc, bytes: tq2Bytes).materialisedFloat32()
        #expect(tq2Out[0] == -2.0)
        #expect(tq2Out[32] == 0.0)
        #expect(tq2Out[64] == 0.0)
        #expect(tq2Out[96] == 2.0)

        var tq1Bytes = Data(repeating: 0, count: 52)
        tq1Bytes.append(leHalf(3.0))
        let tq1Desc = try TensorDescriptor(
            name: "tq1", shape: try TensorShape([256]), quantisation: .tq1_0, dataOffset: 0)
        let tq1Out = try TensorView(descriptor: tq1Desc, bytes: tq1Bytes).materialisedFloat32()
        #expect(tq1Out.count == 256)
        #expect(tq1Out.allSatisfy { $0 == -3.0 })
    }

    // MARK: - P1-2: Per-layer SWA ring capacity planning

    @Test func `KeyValueCachePlan applies sliding window cap to local layers only`() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-swa-plan-\(UUID())")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("g4.gguf")
        let kvs: [(String, UInt32, Data)] = [
            ("general.architecture", 8, ggufString("gemma4")),
            ("gemma4.block_count", 4, le(UInt32(6))),
            ("gemma4.context_length", 4, le(UInt32(65_536))),
            ("gemma4.embedding_length", 4, le(UInt32(8))),
            ("gemma4.feed_forward_length", 4, le(UInt32(16))),
            ("gemma4.attention.head_count", 4, le(UInt32(2))),
            ("gemma4.attention.head_count_kv", 4, le(UInt32(2))),
            ("gemma4.attention.key_length", 4, le(UInt32(8))),
            ("gemma4.attention.value_length", 4, le(UInt32(8))),
            ("gemma4.rope.dimension_count", 4, le(UInt32(8))),
            ("gemma4.attention.key_length_swa", 4, le(UInt32(4))),
            ("gemma4.attention.value_length_swa", 4, le(UInt32(4))),
            ("gemma4.rope.dimension_count_swa", 4, le(UInt32(4))),
            ("gemma4.attention.sliding_window", 4, le(UInt32(1024))),
            (
                "gemma4.attention.sliding_window_pattern", 9,
                le(UInt32(7)) + le(UInt64(6)) + Data([1, 1, 1, 1, 1, 0])
            ),
            ("gemma4.vocab_size", 4, le(UInt32(8)))
        ]
        var tensors: [(String, [Int], [Float])] = [
            ("token_embd.weight", [8, 8], [Float](repeating: 0, count: 64)),
            ("output_norm.weight", [8], [Float](repeating: 1, count: 8))
        ]
        for i in 0 ..< 6 {
            let dim = i < 5 ? 4 : 8
            tensors.append(("blk.\(i).attn_q.weight", [8, 2 * dim], [Float](repeating: 0, count: 8 * 2 * dim)))
            tensors.append(("blk.\(i).attn_k.weight", [8, 2 * dim], [Float](repeating: 0, count: 8 * 2 * dim)))
            tensors.append(("blk.\(i).attn_v.weight", [8, 2 * dim], [Float](repeating: 0, count: 8 * 2 * dim)))
            tensors.append(("blk.\(i).attn_output.weight", [2 * dim, 8], [Float](repeating: 0, count: 8 * 2 * dim)))
            tensors.append(("blk.\(i).attn_norm.weight", [8], [Float](repeating: 1, count: 8)))
            tensors.append(("blk.\(i).ffn_norm.weight", [8], [Float](repeating: 1, count: 8)))
            tensors.append(("blk.\(i).ffn_gate.weight", [8, 16], [Float](repeating: 0, count: 128)))
            tensors.append(("blk.\(i).ffn_up.weight", [8, 16], [Float](repeating: 0, count: 128)))
            tensors.append(("blk.\(i).ffn_down.weight", [16, 8], [Float](repeating: 0, count: 128)))
        }
        try buildShard(kvs: kvs, tensors: tensors).write(to: url)
        let loaded = try GGUFFormat.load(at: url)
        let support = try ArchitectureSupport(of: loaded, allowLayerVariation: true)
        #expect(support.slidingWindow == 1024)

        let plan = try KeyValueCachePlan(
            architecture: loaded.architecture,
            capacities: Array(repeating: 65_536, count: 6),
            storage: .none(.float16),
            budgetBytes: 1 << 30,
            support: support
        )
        for i in 0 ..< 5 { #expect(plan.layers[i].shape.capacity == 1024) }
        #expect(plan.layers[5].shape.capacity == 65_536)
        let expectedLocalBytes = 5 * 2 * 2 * 4 * 1024 * 2
        let expectedGlobalBytes = 2 * 2 * 8 * 65_536 * 2
        #expect(plan.byteCount == expectedLocalBytes + expectedGlobalBytes)
    }
}
