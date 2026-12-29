import BasaltCore
import Foundation
import Testing

@testable import BasaltFormats

/// Regression tests for Wave P2 (bSOTA):
/// - P2-1: Manifold-Constrained Hyper-Connections (`mHC`) Sinkhorn-Knopp doubly-stochastic projection & mixing
/// - P2-2: QSA / NSA block-pooled sparse attention indexer with guaranteed tail retention
/// - P2-3: Engram N-gram hash PLE validation (non-overlapping ranges), O(1) hashing, and `F_NOCACHE` SSD reader
/// - P2-4: `inkling2_loop` partial-core looped transformer geometry & `qwen4exp` GGUF family parsing
/// - P1-2b: Live `HostKeyValueCache.makeSWA` ring eviction on local layers + `.refuse` on global layers
@Suite("Wave P2: mHC, QSA indexer, Engram PLE, inkling2_loop, qwen4exp, and live SWA ring cache")
struct WaveP2FrontierArchitecturesTests {
    // MARK: - P2-1: mHC (Sinkhorn-Knopp + HyperConnections)

    @Test func `mHC Sinkhorn projection yields a doubly-stochastic matrix and mixes streams accurately`() throws {
        let cfg = try HyperConnectionConfig(streamCount: 4, lowRank: 256)
        #expect(cfg.streamCount == 4 && cfg.lowRank == 256)
        #expect(throws: EngineError.self) { _ = try HyperConnectionConfig(streamCount: 1, lowRank: 256) }
        #expect(throws: EngineError.self) { _ = try HyperConnectionConfig(streamCount: 4, lowRank: 0) }

        let logits: [Float] = [
            2.0, -0.5, 0.1, 0.3,
            -0.2, 1.5, 0.4, -0.1,
            0.0, 0.2, 1.8, 0.5,
            0.3, -0.4, 0.2, 2.2
        ]
        let hRes = try HyperConnections.sinkhornProject(logits, size: 4, iterations: 30)
        for v in hRes { #expect(v >= 0 && v.isFinite) }
        for r in 0 ..< 4 {
            let rowSum = (0 ..< 4).reduce(Float(0)) { $0 + hRes[r * 4 + $1] }
            #expect(abs(rowSum - 1.0) < 1e-4)
        }
        for c in 0 ..< 4 {
            let colSum = (0 ..< 4).reduce(Float(0)) { $0 + hRes[$1 * 4 + c] }
            #expect(abs(colSum - 1.0) < 1e-4)
        }

        // Stream collapse & residual update with identity H_res preserves streams + adds hPost * branch.
        let streams: [Float] = [1, 2, 3, 4, 5, 6, 7, 8]  // C=4, d=2
        let collapsed = try HyperConnections.mixInput(
            streams: streams, streamCount: 4, dimension: 2, hPre: [0.25, 0.25, 0.25, 0.25])
        #expect(collapsed == [4.0, 5.0])

        let eye: [Float] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        let updated = try HyperConnections.mixResidual(
            streams: streams, branchOutput: [10, 20], streamCount: 4, dimension: 2,
            hRes: eye, hPost: [1, 0, 0.5, 0])
        #expect(updated == [11, 22, 3, 4, 10, 16, 7, 8])
    }

    // MARK: - P2-2: QSA Sparse Attention Indexer

    @Test func `QSA sparse indexer validates constraints, selects top-k blocks, and always retains the tail block`()
        throws
    {
        #expect(throws: EngineError.self) {
            _ = try SparseAttentionIndexerConfig(headCount: 4, headDimension: 128, topK: 2048, compressRatio: 1)
        }
        #expect(throws: EngineError.self) {
            _ = try SparseAttentionIndexerConfig(headCount: 4, headDimension: 128, topK: 10, compressRatio: 4)
        }
        let cfg = try SparseAttentionIndexerConfig(headCount: 4, headDimension: 128, topK: 12, compressRatio: 4)
        #expect(cfg.selectedBlockCount == 3)

        // 6 blocks: block 5 (tail) has lowest score (-100), yet MUST still be selected alongside top 2 non-tail (1, 3).
        let selected = SparseAttentionIndexer.selectBlocks(
            blockScores: [0.1, 9.5, 0.2, 8.0, 1.0, -100.0], config: cfg)
        #expect(selected == [1, 3, 5])
        let ranges = SparseAttentionIndexer.tokenRanges(forBlocks: selected, totalTokens: 22, compressRatio: 4)
        #expect(ranges == [4 ..< 8, 12 ..< 16, 20 ..< 22])
    }

    // MARK: - P2-3: Engram N-Gram Hash PLE + F_NOCACHE SSD Table Reader

    @Test func `Engram validates non-overlapping ranges, hashes deterministically in-bounds, and reads SSD rows`()
        throws
    {
        // Reject overlapping head ranges (hostile checkpoint guard).
        #expect(throws: EngineError.self) {
            _ = try EngramConfig(
                ngramSize: 3, headsPerNgram: 1, multipliers: [17, 31, 47],
                headOffsets: [0, 5], headVocabSizes: [10, 10], layers: [1], tableSize: 20)
        }
        let cfg = try EngramConfig(
            ngramSize: 3, headsPerNgram: 2, multipliers: [1009, 2003, 3001],
            headOffsets: [0, 16, 32, 48], headVocabSizes: [16, 16, 16, 16], layers: [1], tableSize: 64)
        #expect(cfg.totalHeads == 4)

        let ids = EngramLookup.hashIndices(tokens: [42, 7, 99, 13], position: 3, config: cfg)
        #expect(ids.count == 4)
        for (h, idx) in ids.enumerated() {
            #expect(idx >= cfg.headOffsets[h] && idx < cfg.headOffsets[h] + cfg.headVocabSizes[h])
        }
        // Deterministic across repeated calls.
        #expect(ids == EngramLookup.hashIndices(tokens: [42, 7, 99, 13], position: 3, config: cfg))

        // Direct F_NOCACHE pread reader gathers exact float rows from an SSD-backed table.
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-engram-\(UUID())")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let fileURL = dir.appendingPathComponent("engram.bin")
        var raw = Data()
        for row in 0 ..< 64 {
            for col in 0 ..< 4 {
                let b = Float(row * 10 + col).bitPattern
                raw.append(
                    contentsOf: [
                        UInt8(b & 0xFF), UInt8((b >> 8) & 0xFF), UInt8((b >> 16) & 0xFF), UInt8((b >> 24) & 0xFF)
                    ])
            }
        }
        try raw.write(to: fileURL)
        let desc = try TensorDescriptor(
            name: "ple.table", shape: try TensorShape([4, 64]), quantisation: .none(.float32), dataOffset: 0)
        let reader = try EngramTableReader(url: fileURL, descriptor: desc)
        let gathered = try reader.gatherRows([0, 17, 63])
        #expect(gathered == [0, 1, 2, 3, 170, 171, 172, 173, 630, 631, 632, 633])
    }

    // MARK: - P2-4: inkling2_loop partial-core loop & qwen4exp metadata

    @Test func `partial-core loop maps logical layers cleanly across prelude, looped core, and epilogue`() throws {
        // 10 physical layers, core [2..<6] (4 layers) looped 3 times -> 2 + 12 + 4 = 18 logical layers!
        var meta = ModelMetadata()
        meta["general.architecture"] = .string("inkling2_loop")
        meta["inkling2_loop.block_count"] = .integer(10)
        meta["inkling2_loop.loop.count"] = .integer(3)
        meta["inkling2_loop.loop.core_start"] = .integer(2)
        meta["inkling2_loop.loop.core_end"] = .integer(6)
        meta["inkling2_loop.embedding_length"] = .integer(64)
        meta["inkling2_loop.feed_forward_length"] = .integer(128)
        meta["inkling2_loop.attention.head_count"] = .integer(4)
        meta["inkling2_loop.attention.head_count_kv"] = .integer(2)
        meta["inkling2_loop.vocab_size"] = .integer(128)
        meta["inkling2_loop.context_length"] = .integer(4096)

        let arch = try GGUFArchitecture.metadata(from: meta)
        #expect(arch.layerCount == 18)
        #expect(arch.physicalLayerCount == 10)
        #expect(arch.loopRange == 2 ..< 6)
        let mapped = (0 ..< 18).map { arch.physicalLayer(forLogical: $0) }
        #expect(mapped == [0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7, 8, 9])

        // qwen4exp family parses with halved text-only rotation and gated attention output.
        var q4 = ModelMetadata()
        q4["general.architecture"] = .string("qwen4exp")
        q4["qwen4exp.block_count"] = .integer(4)
        q4["qwen4exp.embedding_length"] = .integer(64)
        q4["qwen4exp.feed_forward_length"] = .integer(128)
        q4["qwen4exp.attention.head_count"] = .integer(4)
        q4["qwen4exp.attention.head_count_kv"] = .integer(2)
        q4["qwen4exp.vocab_size"] = .integer(128)
        q4["qwen4exp.context_length"] = .integer(4096)
        q4["qwen4exp.expert_count"] = .integer(8)
        q4["qwen4exp.expert_used_count"] = .integer(2)
        let q4Arch = try GGUFArchitecture.metadata(from: q4)
        #expect(q4Arch.ropePairing == .halved)
        #expect(q4Arch.attentionOutputGate)
        #expect(q4Arch.sparsity?.expertCount == 8)
    }

    // MARK: - P1-2b: Live HostKeyValueCache.makeSWA ring execution

    private static func makeMinimalSWAGGUF(at url: URL) throws {
        func le<T: FixedWidthInteger>(_ value: T) -> Data {
            var b: [UInt8] = []
            for i in 0 ..< MemoryLayout<T>.size { b.append(UInt8(truncatingIfNeeded: value >> (i * 8))) }
            return Data(b)
        }
        func gstr(_ s: String) -> Data { le(UInt64(s.utf8.count)) + Data(s.utf8) }
        let kvs: [(String, UInt32, Data)] = [
            ("general.architecture", 8, gstr("gemma4")),
            ("gemma4.block_count", 4, le(UInt32(2))),
            ("gemma4.context_length", 4, le(UInt32(16))),
            ("gemma4.embedding_length", 4, le(UInt32(8))),
            ("gemma4.feed_forward_length", 4, le(UInt32(16))),
            ("gemma4.attention.head_count", 4, le(UInt32(1))),
            ("gemma4.attention.head_count_kv", 4, le(UInt32(1))),
            ("gemma4.attention.key_length", 4, le(UInt32(8))),
            ("gemma4.attention.value_length", 4, le(UInt32(8))),
            ("gemma4.rope.dimension_count", 4, le(UInt32(8))),
            ("gemma4.attention.key_length_swa", 4, le(UInt32(4))),
            ("gemma4.attention.value_length_swa", 4, le(UInt32(4))),
            ("gemma4.rope.dimension_count_swa", 4, le(UInt32(4))),
            ("gemma4.attention.sliding_window", 4, le(UInt32(4))),
            ("gemma4.attention.sliding_window_pattern", 9, le(UInt32(7)) + le(UInt64(2)) + Data([1, 0])),
            ("gemma4.vocab_size", 4, le(UInt32(8)))
        ]
        var tensors: [(String, [Int], Int)] = [("token_embd.weight", [8, 8], 64), ("output_norm.weight", [8], 8)]
        for i in 0 ..< 2 {
            let d = i == 0 ? 4 : 8
            tensors += [
                ("blk.\(i).attn_q.weight", [8, d], 8 * d), ("blk.\(i).attn_k.weight", [8, d], 8 * d),
                ("blk.\(i).attn_v.weight", [8, d], 8 * d), ("blk.\(i).attn_output.weight", [d, 8], 8 * d),
                ("blk.\(i).attn_norm.weight", [8], 8), ("blk.\(i).ffn_norm.weight", [8], 8),
                ("blk.\(i).ffn_gate.weight", [8, 16], 128), ("blk.\(i).ffn_up.weight", [8, 16], 128),
                ("blk.\(i).ffn_down.weight", [16, 8], 128)
            ]
        }
        var out = Data([0x47, 0x47, 0x55, 0x46]) + le(UInt32(3)) + le(UInt64(tensors.count)) + le(UInt64(kvs.count))
        for (k, t, v) in kvs { out.append(gstr(k) + le(t) + v) }
        var dataSec = Data()
        for (name, shape, count) in tensors {
            let pad = (32 - (dataSec.count % 32)) % 32
            if pad > 0 { dataSec.append(Data(repeating: 0, count: pad)) }
            out.append(gstr(name) + le(UInt32(shape.count)))
            for dim in shape { out.append(le(UInt64(dim))) }
            out.append(le(UInt32(0)) + le(UInt64(dataSec.count)))
            dataSec.append(Data(repeating: 0, count: count * 4))
        }
        let hpad = (32 - (out.count % 32)) % 32
        if hpad > 0 { out.append(Data(repeating: 0, count: hpad)) }
        out.append(dataSec)
        try out.write(to: url)
    }

    @Test func `HostKeyValueCache makeSWA wraps local SWA layers in a ring while preserving full global layers`()
        throws
    {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-live-swa-\(UUID())")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("g4-swa.gguf")
        try Self.makeMinimalSWAGGUF(at: url)

        let loaded = try GGUFFormat.load(at: url)
        let support = try ArchitectureSupport(of: loaded, allowLayerVariation: true)
        let cache = try HostKeyValueCache.makeSWA(
            architecture: loaded.architecture, capacity: 16, storage: .none(.float32),
            budgetBytes: 1 << 20, support: support)

        #expect(try cache.eviction(ofLayer: 0) == .slidingWindow)
        #expect(try cache.eviction(ofLayer: 1) == .refuse)

        for step in 0 ..< 7 {
            let localVals = [Float](repeating: Float(step + 1), count: 4)
            let localBytes = Data(
                localVals.flatMap { f -> [UInt8] in
                    let b = f.bitPattern
                    return [UInt8(b & 0xFF), UInt8((b >> 8) & 0xFF), UInt8((b >> 16) & 0xFF), UInt8((b >> 24) & 0xFF)]
                })
            let lDesc = try TensorDescriptor(
                name: "k0", shape: try TensorShape([4, 1]), quantisation: .none(.float32), dataOffset: 0)
            let lView = try TensorView(descriptor: lDesc, bytes: localBytes)
            try cache.append(keys: lView, values: lView, layer: 0, tokenCount: 1)

            let globalBytes = Data(repeating: 0, count: 8 * 4)
            let gDesc = try TensorDescriptor(
                name: "k1", shape: try TensorShape([8, 1]), quantisation: .none(.float32), dataOffset: 0)
            let gView = try TensorView(descriptor: gDesc, bytes: globalBytes)
            try cache.append(keys: gView, values: gView, layer: 1, tokenCount: 1)
        }
        #expect(cache.length(ofLayer: 0) == 4)
        #expect(cache.evictedCount(ofLayer: 0) == 3)
        #expect(cache.length(ofLayer: 1) == 7)
        #expect(cache.evictedCount(ofLayer: 1) == 0)
    }
}
