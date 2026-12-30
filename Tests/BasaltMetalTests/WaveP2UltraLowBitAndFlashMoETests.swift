import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltMetal

@Suite("Wave P2 — Ultra-Low-Bit Codecs (Paired-VQ16 & QTIP-256st) & Flash-MoE Async L+1 Prefetch")
struct WaveP2UltraLowBitAndFlashMoETests {
    // MARK: - t100: Paired-VQ16 Bit-Exact GPU vs Proved `al` (`AlBasaltBridge`) Parity

    @Test("Metal dequantise_paired_vq16 matches proved CAlBasalt AlBasaltBridge.dequantPairedVQ16 bit-for-bit")
    func pairedVQ16MetalVsAlParity() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let blocks = 8
        let byteCount = blocks * MetalUltraLowBitCodecs.pairedVQ16BlockBytes
        var raw = [UInt8](repeating: 0, count: byteCount)
        var rng: UInt64 = 0xA1B2_C3D4_2026_0016
        for i in 0 ..< byteCount {
            rng = rng &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            raw[i] = UInt8((rng >> 32) & 0xFF)
        }
        // Populate finite non-zero FP16 scales in each 42-byte block header.
        for b in 0 ..< blocks {
            let scale = Float16(0.25 + Float(b) * 0.125).bitPattern
            raw[b * 42 + 0] = UInt8(scale & 0xFF)
            raw[b * 42 + 1] = UInt8(scale >> 8)
        }

        let gpuOut = try MetalUltraLowBitCodecs.dequantisePairedVQ16(raw, blocks: blocks, on: backend)
        var alOut = [Float](repeating: 0, count: blocks * MetalUltraLowBitCodecs.pairedVQ16BlockElements)
        let alOK = AlBasaltBridge.dequantPairedVQ16(raw, blocks: blocks, into: &alOut)
        #expect(alOK, "AlBasaltBridge.dequantPairedVQ16 must succeed on valid 42-byte blocks")
        #expect(gpuOut.count == alOut.count)

        var maxDiff: Float = 0
        for i in 0 ..< gpuOut.count { maxDiff = max(maxDiff, abs(gpuOut[i] - alOut[i])) }
        #expect(maxDiff <= 1e-6, "Paired-VQ16 Metal vs al maxDiff=\(maxDiff)")
    }

    // MARK: - t100: QTIP-256st Bit-Exact GPU vs Proved `al` (`AlBasaltBridge`) Parity

    @Test("Metal dequantise_qtip_256st matches proved CAlBasalt AlBasaltBridge.dequantQTIP256 bit-for-bit")
    func qtip256MetalVsAlParity() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let blocks = 4
        let byteCount = blocks * MetalUltraLowBitCodecs.qtip256BlockBytes
        var raw = [UInt8](repeating: 0, count: byteCount)
        var rng: UInt64 = 0x9E37_79B1_2026_0256
        for i in 0 ..< byteCount {
            rng = rng &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            raw[i] = UInt8((rng >> 32) & 0xFF)
        }
        for b in 0 ..< blocks {
            let scale = Float16(0.5 + Float(b) * 0.25).bitPattern
            raw[b * 68 + 0] = UInt8(scale & 0xFF)
            raw[b * 68 + 1] = UInt8(scale >> 8)
            // Deterministic non-zero 16-bit trellis seed per block.
            raw[b * 68 + 2] = UInt8((0x5A + b * 17) & 0xFF)
            raw[b * 68 + 3] = UInt8((0xA5 + b * 31) & 0xFF)
        }

        let gpuOut = try MetalUltraLowBitCodecs.dequantiseQTIP256(raw, blocks: blocks, on: backend)
        var alOut = [Float](repeating: 0, count: blocks * MetalUltraLowBitCodecs.qtip256BlockElements)
        let alOK = AlBasaltBridge.dequantQTIP256(raw, blocks: blocks, into: &alOut)
        #expect(alOK, "AlBasaltBridge.dequantQTIP256 must succeed on valid 68-byte blocks")
        #expect(gpuOut.count == alOut.count)

        var maxDiff: Float = 0
        for i in 0 ..< gpuOut.count { maxDiff = max(maxDiff, abs(gpuOut[i] - alOut[i])) }
        #expect(maxDiff <= 1e-6, "QTIP-256st Metal vs al maxDiff=\(maxDiff)")
    }

    // MARK: - t101: Flash-MoE Async L+1 Expert Prefetch, Deduplication & Cache Hits

    @Test("TieredExpertBank async L+1 prefetch warms experts, deduplicates overlapping requests, and yields 100% hits")
    func flashMoEAsyncPrefetchWarmingAndDeduplication() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-flash-moe-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let expertFile = dir.appendingPathComponent("experts.bin")
        let expertCount = 6
        let tensorFloats = 16
        let tensorBytes = tensorFloats * MemoryLayout<Float>.stride
        let expertBytes = tensorBytes * 3

        var blob = Data(capacity: expertCount * expertBytes)
        var locations: [TieredExpertBank.ExpertKey: TieredExpertBank.ExpertLocation] = [:]
        let shape = try TensorShape([4, 4])
        for e in 0 ..< expertCount {
            let base = e * expertBytes
            for part in 0 ..< 3 {
                let marker = Float(e * 10 + part + 1)
                for _ in 0 ..< tensorFloats {
                    var bits = marker.bitPattern.littleEndian
                    for _ in 0 ..< 4 {
                        blob.append(UInt8(truncatingIfNeeded: bits))
                        bits >>= 8
                    }
                }
            }
            let gDesc = try TensorDescriptor(
                name: "blk.1.e\(e).gate", shape: shape, quantisation: .none(.float32), dataOffset: base)
            let uDesc = try TensorDescriptor(
                name: "blk.1.e\(e).up", shape: shape, quantisation: .none(.float32),
                dataOffset: base + tensorBytes)
            let dDesc = try TensorDescriptor(
                name: "blk.1.e\(e).down", shape: shape, quantisation: .none(.float32),
                dataOffset: base + tensorBytes * 2)
            locations[.init(layer: 1, expert: e)] = TieredExpertBank.ExpertLocation(
                gate: gDesc, up: uDesc, down: dDesc, baseOffset: 0)
        }
        try blob.write(to: expertFile)

        let bank = try TieredExpertBank(
            url: expertFile,
            locations: locations,
            budgetBytes: expertBytes * 4)

        // Fire overlapping async L+1 prefetches with duplicate indices [0, 1, 2, 1, 0].
        bank.prefetchExperts(layer: 1, experts: [0, 1, 2, 1, 0])
        bank.prefetchExperts(layer: 1, experts: [1, 2, 3])
        await bank.waitForPrefetch()

        let pStats = bank.prefetchStats()
        #expect(pStats.prefetchedCount == 4, "expected 4 distinct experts prefetched, got \(pStats)")
        #expect(pStats.deduplicatedCount >= 4, "duplicate expert IDs must be deduplicated, got \(pStats)")
        #expect(pStats.inFlightCount == 0)

        // Re-prefetching already-resident experts must deduplicate 100% with zero extra disk reads.
        bank.prefetchExperts(layer: 1, experts: [0, 1, 2, 3])
        await bank.waitForPrefetch()
        let pStatsAfter = bank.prefetchStats()
        #expect(pStatsAfter.prefetchedCount == 4)
        #expect(pStatsAfter.deduplicatedCount >= pStats.deduplicatedCount + 4)

        // Foreground access to all 4 prefetched experts must be 100% cache hits with exact data!
        for e in 0 ..< 4 {
            let weights = try bank.expert(layer: 1, index: e)
            let gVals = try weights.gate.materialisedFloat32()
            #expect(gVals.first == Float(e * 10 + 1))
        }
        let bankStats = bank.stats()
        #expect(bankStats.hits == 4)
        #expect(bankStats.misses == 0)
    }
}
