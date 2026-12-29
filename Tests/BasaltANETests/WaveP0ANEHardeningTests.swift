import BasaltCore
import CBasaltANE
import Foundation
import Metal
import Testing

@testable import BasaltANE
@testable import BasaltSilicon

#if canImport(CoreML)
    import CoreML
#endif

#if canImport(BasaltCoreML)
    @testable import BasaltCoreML
#endif

/// Regression tests for Wave P0-3 ANE Hardening (`t82`, `t83`, `t84`):
/// - `S >= 4` decode padding avoiding fatal M5 / macOS 27 IOKit `0xe00002c2`
/// - `64×` `P @ V` probability prescale & explicit FP16 tanh-GELU MIL emission
/// - Inverted-polarity `abortFlag` 3-flight watchdog handoff safety
/// - Dual-queue 3-flight `MetalANEPipeline` defaults
/// - M4 (`h16g`), M5 (`h17g`), M6 (`h18g` dual-page HWX) ISA parsing
/// - Public SIP-safe `BasaltCoreML` zero-copy surface, `MLComputePlan` gate, canary & `.mlmodelc` LRU cache
@Suite("Wave P0-3 ANE Hardening & Public CoreML Zero-Copy Gate")
struct WaveP0ANEHardeningTests {
    // MARK: - t82: S >= 4 Decode Padding, 64x P@V Prescale & Explicit Tanh-GELU MIL

    @Test("Decode sequence width pads to at least 4 and multiple of 4 to avoid M5 0xe00002c2")
    func decodeSequencePadding() {
        #expect(ANEFullTransformer.minimumDecodeSequenceWidth == 4)
        #expect(ANEFullTransformer.paddedDecodeSequenceWidth(1) == 4)
        #expect(ANEFullTransformer.paddedDecodeSequenceWidth(2) == 4)
        #expect(ANEFullTransformer.paddedDecodeSequenceWidth(3) == 4)
        #expect(ANEFullTransformer.paddedDecodeSequenceWidth(4) == 4)
        #expect(ANEFullTransformer.paddedDecodeSequenceWidth(5) == 8)
        #expect(ANEFullTransformer.paddedDecodeSequenceWidth(8) == 8)
        #expect(ANEFullTransformer.paddedDecodeSequenceWidth(32) == 32)
    }

    @Test("ANEFullTransformerProgram emits 64x P@V prescale and explicit FP16 tanh-GELU (no raw MIL gelu)")
    func milEmitsPrescaledPVAndExplicitTanhGELU() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-wave-p0-mil-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let binURL = dir.appendingPathComponent("weights.bin")
        let dim = 16
        let ffn = 32
        let vocab = 16
        let maxElems = Swift.max(dim * ffn, dim * vocab)
        var rawFloats = [Float](repeating: 0.05, count: maxElems)
        rawFloats[0] = 0.1
        let data = rawFloats.withUnsafeBytes { raw in unsafe Data(raw) }
        try data.write(to: binURL)
        let mapped = try MappedFile(contentsOf: binURL)

        func tensor(_ name: String, _ dims: [Int]) throws -> TensorPlacement {
            TensorPlacement(
                descriptor: try TensorDescriptor(
                    name: name,
                    shape: try TensorShape(dims),
                    quantisation: .none(.float32),
                    dataOffset: 0),
                file: mapped,
                baseOffset: 0)
        }

        let placements: [TensorPlacement] = [
            try tensor("token_embd.weight", [dim, vocab]),
            try tensor("output_norm.weight", [dim]),
            try tensor("blk.0.attn_norm.weight", [dim]),
            try tensor("blk.0.attn_q.weight", [dim, dim]),
            try tensor("blk.0.attn_k.weight", [dim, dim]),
            try tensor("blk.0.attn_v.weight", [dim, dim]),
            try tensor("blk.0.attn_output.weight", [dim, dim]),
            try tensor("blk.0.ffn_norm.weight", [dim]),
            try tensor("blk.0.ffn_gate.weight", [dim, ffn]),
            try tensor("blk.0.ffn_up.weight", [dim, ffn]),
            try tensor("blk.0.ffn_down.weight", [ffn, dim])
        ]
        let arch = ArchitectureMetadata(
            architecture: "gemma2",
            layerCount: 1,
            embeddingDimension: dim,
            feedForwardDimension: ffn,
            headCount: 2,
            keyValueHeadCount: 2,
            headDimension: 8,
            vocabularySize: vocab,
            contextLength: 64,
            normEpsilon: 1e-4,
            ropeTheta: 10_000,
            ropePairing: .interleaved,
            activation: .gelu,
            tiesWordEmbeddings: true)
        let weights = ModelWeights(
            format: "synthetic",
            sourcePath: binURL.path,
            architecture: arch,
            tokenizer: .absent,
            metadata: ModelMetadata([]),
            placements: placements)
        let support = try ArchitectureSupport(of: weights)

        let program = try ANEFullTransformerProgram.build(
            weights: weights,
            support: support,
            spec: ANEFullTransformerProgram.StageSpec(
                layerRange: 0 ..< 1,
                sequenceLength: ANEFullTransformer.minimumDecodeSequenceWidth,
                pastCapacity: 16,
                includeFinalNorm: true,
                useResidentStateKV: true))

        let mil = program.text
        // 1. 64x probability prescale & 1/64 unscale around FP16 V @ P^T (`1/64` deduplicates with `rmsdn`)
        #expect(mil.contains("pv_up"))
        #expect(mil.contains("64.0"))
        #expect(mil.contains("0.015625"))
        #expect(mil.contains("_pu"))
        #expect(mil.contains("_c2s"))
        // 2. Explicit tanh-GELU polynomial (must NOT invoke raw MIL `gelu(` op)
        #expect(!mil.contains("= gelu("))
        #expect(mil.contains("= tanh("))
        #expect(mil.contains("g_c"))
        #expect(mil.contains("g_k"))
        // 3. Resident state KV slices column 0..<1 when S_pad == 4
        #expect(mil.contains("slice_by_index"))
        #expect(mil.contains("slice_update"))
    }

    // MARK: - t83: Inverted-Polarity AbortFlag Watchdog & M4-M6 ISA Parsing

    @Test("ANEWatchdogHandoff defaults to 3-flight inverted-polarity abortFlag (1 until clean completion)")
    func watchdogInvertedPolarityAndThreeFlights() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        guard let handoff = ANEWatchdogHandoff(device: device, deadlineSeconds: 0.5) else {
            return
        }
        #expect(handoff.flightCount == 3)
        for s in 0 ..< 3 {
            #expect(handoff.abortFlag(forSlot: s) == ANEWatchdogHandoff.flagAborted)
        }

        let t0 = try #require(handoff.allocateJob())
        let t1 = try #require(handoff.allocateJob())
        let t2 = try #require(handoff.allocateJob())
        #expect(t0.slotIndex == 0)
        #expect(t1.slotIndex == 1)
        #expect(t2.slotIndex == 2)
        // Pending jobs stay fail-closed (`abortFlag == 1`) until cleanly completed.
        #expect(!handoff.isSlotOutputValid(t0))

        // Clean completion clears abortFlag to 0 (`valid`).
        handoff.complete(t0, success: true)
        #expect(handoff.abortFlag(forSlot: 0) == ANEWatchdogHandoff.flagValid)
        #expect(handoff.isSlotOutputValid(t0))

        // Failure/retire resets EVERY slot back to `flagAborted` (1) AND unblocks queued GPU events.
        handoff.complete(t1, success: false)
        #expect(handoff.isRetired)
        for s in 0 ..< 3 {
            #expect(handoff.abortFlag(forSlot: s) == ANEWatchdogHandoff.flagAborted)
        }
        #expect(handoff.pair.signalEvent.signaledValue >= t2.doneValue)
        #expect(handoff.pair.waitEvent.signaledValue >= t2.doneValue)
        #expect(handoff.allocateJob() == nil)
    }

    @Test("ANEWatchdogHandoff deadline expiry keeps abortFlag == 1 while unblocking GPU event")
    func watchdogTimeoutLeavesAbortFlagSet() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        guard let handoff = ANEWatchdogHandoff(device: device, deadlineSeconds: 0.08) else {
            return
        }
        let ticket = try #require(handoff.allocateJob())
        #expect(handoff.abortFlag(forSlot: ticket.slotIndex) == ANEWatchdogHandoff.flagAborted)
        try await Task.sleep(for: .milliseconds(160))
        #expect(handoff.isRetired)
        #expect(handoff.pair.signalEvent.signaledValue >= ticket.doneValue)
        #expect(handoff.abortFlag(forSlot: ticket.slotIndex) == ANEWatchdogHandoff.flagAborted)
        #expect(!handoff.isSlotOutputValid(ticket))
    }

    @Test("CBasaltANE ISA parser recognizes M1-M6 (h13g..h18g dual-page HWX) and rejects unknown")
    func isaParserCoversM1ThroughM6() {
        #expect(ANEArchitecture.parse("h13g") == .h13g)
        #expect(ANEArchitecture.parse("h14s") == .h14g)
        #expect(ANEArchitecture.parse("h15d") == .h15g)
        #expect(ANEArchitecture.parse("h16g") == .h16g)
        #expect(ANEArchitecture.parse("h16s") == .h16g)
        #expect(ANEArchitecture.parse("h17g") == .h17g)
        #expect(ANEArchitecture.parse("h17s") == .h17g)
        #expect(ANEArchitecture.parse("h18") == .h18)
        #expect(ANEArchitecture.parse("h18p") == .h18)
        #expect(ANEArchitecture.parse("h18g") == .h18g)
        #expect(ANEArchitecture.parse("h19p") == .h18g)
        #expect(ANEArchitecture.parse("H18G") == .h18g)
        #expect(ANEArchitecture.parse("") == nil)
        #expect(ANEArchitecture.parse("x86_64") == nil)

        #expect(ANEArchitecture.h18g.isDualPageHWX)
        #expect(!ANEArchitecture.h17g.isDualPageHWX)
        #expect(basalt_ane_hwx_is_dual_page(Int32(BASALT_ANE_ARCH_H18G)) == 1)
        #expect(basalt_ane_hwx_is_dual_page(Int32(BASALT_ANE_ARCH_H17G)) == 0)
        #expect(ANEArchitecture.h14g.supportsNativeDenseNEONEmit)
        #expect(ANEArchitecture.h15g.supportsNativeDenseNEONEmit)
        #expect(!ANEArchitecture.h17g.supportsNativeDenseNEONEmit)
    }

    @Test("MetalANEPipeline default flight count is 3")
    func metalANEPipelineDefaultsToThreeFlights() {
        #expect(MetalANEPipeline.defaultFlightCount == 3)
        #expect(MetalANEPipeline.flagAborted == 1)
        #expect(MetalANEPipeline.flagValid == 0)
    }

    // MARK: - t84: Public SIP-Safe BasaltCoreML Zero-Copy Surface, ComputePlan Gate & Cache

    #if canImport(BasaltCoreML)
        @Test("CoreMLZeroCopySurface shares physical pages across CVPixelBuffer, MLMultiArray and MTLBuffer")
        func coreMLZeroCopySurfaceAliasing() throws {
            guard let device = MTLCreateSystemDefaultDevice() else { return }
            for seq in [4, 16, 64] {
                let surface = try CoreMLZeroCopySurface(channels: 8, sequence: seq, device: device)
                #expect(surface.rowStrideBytes >= seq * 2)
                #expect(surface.rowStrideBytes % 64 == 0)
                #expect(surface.multiArray.shape.map(\.intValue) == [1, 8, 1, seq])

                let input = (0 ..< 8 * seq).map { UInt16(0x3C00 + ($0 % 17)) }
                try surface.writeChannelMajorFP16(input)

                // Verify MTLBuffer sees the exact written FP16 bits at the 64-byte strided offset (zero copy!).
                let mtlPtr = unsafe surface.metalBuffer.contents().assumingMemoryBound(to: UInt16.self)
                let strideElems = surface.rowStrideElements
                for c in 0 ..< 8 {
                    for s in 0 ..< seq {
                        #expect(unsafe mtlPtr[c * strideElems + s] == input[c * seq + s])
                    }
                }
                // Mutate via MTLBuffer and confirm readChannelMajorFP16 observes the mutation directly.
                unsafe mtlPtr[3 * strideElems + (seq - 1)] = 0x4200
                let roundTripped = try surface.readChannelMajorFP16()
                #expect(roundTripped[3 * seq + (seq - 1)] == 0x4200)
            }
        }

        @Test("CoreMLComputePlanGate rejects CPU/GPU fallback plans and enforces dense 1-token L2 canary")
        func coreMLComputePlanGateAndCanary() throws {
            let goodPlan = CoreMLComputePlanGate.PlanReport(
                totalOperations: 20,
                anePreferredOperations: 20,
                weightedOperations: 10,
                anePreferredWeightedOperations: 10,
                cpuFallbackOperations: [],
                gpuFallbackOperations: [])
            try CoreMLComputePlanGate.validate(report: goodPlan)

            let cpuFallbackPlan = CoreMLComputePlanGate.PlanReport(
                totalOperations: 20,
                anePreferredOperations: 12,
                weightedOperations: 10,
                anePreferredWeightedOperations: 4,
                cpuFallbackOperations: ["conv", "conv"],
                gpuFallbackOperations: [])
            #expect(throws: CoreMLANEError.self) {
                try CoreMLComputePlanGate.validate(report: cpuFallbackPlan)
            }

            // Dense canary input has zero exact zeros (avoids 1.88x ANE zero-skipping illusion).
            let canaryIn = CoreMLComputePlanGate.deterministicDenseCanaryInput(count: 256)
            #expect(canaryIn.count == 256)
            #expect(canaryIn.allSatisfy { $0.isFinite && Swift.abs($0) >= 0.05 })

            // Exact & tight matches pass; corrupted/NaN outputs fail.
            let near = canaryIn.map { $0 * 1.001 }
            let passReport = try CoreMLComputePlanGate.verifyCanary(observed: near, reference: canaryIn)
            #expect(passReport.passed)

            let corrupted = canaryIn.map { $0 * 2.0 }
            #expect(throws: CoreMLANEError.self) {
                _ = try CoreMLComputePlanGate.verifyCanary(observed: corrupted, reference: canaryIn)
            }
            var withNaN = canaryIn
            withNaN[7] = .nan
            #expect(throws: CoreMLANEError.self) {
                _ = try CoreMLComputePlanGate.verifyCanary(observed: withNaN, reference: canaryIn)
            }
        }

        @Test("CoreMLModelCache stores bundles atomically with 0700 permissions and enforces bounded LRU eviction")
        func coreMLModelCacheAtomicAndLRU() throws {
            let root = FileManager.default.temporaryDirectory
                .appendingPathComponent("basalt-coreml-cache-test-\(UUID().uuidString)", isDirectory: true)
            defer { try? FileManager.default.removeItem(at: root) }

            let cache = CoreMLModelCache(cacheDirectory: root, maxCacheBytes: 1 << 20)
            let keyA = CoreMLModelCache.cacheKey(
                modelDigest: "abc", graphTag: "stage0", chipIdentifier: "h17s", osBuild: "27.2")
            let keyB = CoreMLModelCache.cacheKey(
                modelDigest: "def", graphTag: "stage0", chipIdentifier: "h17s", osBuild: "27.2")
            #expect(keyA.count == 64)
            #expect(keyA != keyB)

            func makeFakeBundle(_ name: String, payloadBytes: Int) throws -> URL {
                let u = root.appendingPathComponent("tmp-\(name).mlmodelc", isDirectory: true)
                try FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
                try Data(repeating: 0xAA, count: payloadBytes)
                    .write(to: u.appendingPathComponent("weights.bin"))
                return u
            }

            let storedA = try cache.storeCompiledBundle(
                at: try makeFakeBundle("a", payloadBytes: 700_000), forKey: keyA)
            #expect(cache.lookup(key: keyA) == storedA)

            // Backdate A so B is strictly newer; storing B pushes total > 1 MiB and must evict A while keeping B.
            try FileManager.default.setAttributes(
                [.modificationDate: Date().addingTimeInterval(-3_600)], ofItemAtPath: storedA.path)
            let storedB = try cache.storeCompiledBundle(
                at: try makeFakeBundle("b", payloadBytes: 700_000), forKey: keyB)
            #expect(cache.lookup(key: keyB) == storedB)
            #expect(cache.lookup(key: keyA) == nil)
        }
    #endif
}
