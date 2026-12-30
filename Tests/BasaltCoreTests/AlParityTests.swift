import BasaltCore
import Foundation
import Testing

@Suite("Phase 1 CAlBasalt — Bit-Exact Differential Parity (al proven mod vs Swift BasaltCore)")
struct AlParityTests {
    @Test("CAlBasalt XCFramework is linked and available on Apple Silicon")
    func bridgeAvailable() {
        #if os(macOS) || os(iOS)
            #expect(AlBasaltBridge.isAvailable)
        #endif
    }

    @Test("al dequantMXFP4, NVFP4, TQ1_0, TQ2_0 match Swift BlockDequantiser bit-for-bit across random blocks")
    func microscalingAndTernaryBitExactParity() throws {
        guard AlBasaltBridge.isAvailable else { return }
        let cases: [(QuantisationScheme, Int)] = [
            (.mxfp4, 128),
            (.nvfp4, 128),
            (.tq1_0, 256),
            (.tq2_0, 256)
        ]
        for (scheme, cols) in cases {
            let rows = 4
            let totalElements = rows * cols
            let byteCount = try scheme.byteCount(forElements: totalElements)
            var raw = [UInt8](repeating: 0, count: byteCount)
            var rng: UInt64 = 0xA1_BA5A_1700_0001
            for i in 0 ..< byteCount {
                rng = rng &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                raw[i] = UInt8((rng >> 32) & 0xFF)
            }
            // Keep scales finite & well-conditioned
            if scheme == .tq1_0 {
                for b in 0 ..< (totalElements / 256) {
                    let h = Float16(0.75).bitPattern
                    raw[b * 54 + 52] = UInt8(h & 0xFF)
                    raw[b * 54 + 53] = UInt8(h >> 8)
                }
            } else if scheme == .tq2_0 {
                for b in 0 ..< (totalElements / 256) {
                    let h = Float16(0.375).bitPattern
                    raw[b * 66 + 64] = UInt8(h & 0xFF)
                    raw[b * 66 + 65] = UInt8(h >> 8)
                }
            } else if scheme == .mxfp4 {
                for b in 0 ..< (totalElements / 32) { raw[b * 17] = UInt8(120 + (b % 16)) }
            } else if scheme == .nvfp4 {
                for b in 0 ..< (totalElements / 64) {
                    for s in 0 ..< 4 { raw[b * 36 + s] = UInt8(0x28 + ((b + s) % 24)) }
                }
            }

            let shape = try TensorShape([cols, rows])
            let desc = try TensorDescriptor(
                name: "w_\(scheme)", shape: shape, quantisation: scheme, dataOffset: 0)
            let view = try TensorView(descriptor: desc, bytes: Data(raw))
            var swiftOut = MutableTensor(dataType: .float32, shape: shape)
            try BlockDequantiser.dequantise(view, into: &swiftOut)
            let swiftVals = try swiftOut.toFloat32Array()

            var alVals = [Float](repeating: 0, count: totalElements)
            let ok: Bool =
                switch scheme {
                    case .mxfp4: AlBasaltBridge.dequantMXFP4(raw, blocks: totalElements / 32, into: &alVals)
                    case .nvfp4: AlBasaltBridge.dequantNVFP4(raw, blocks: totalElements / 64, into: &alVals)
                    case .tq1_0: AlBasaltBridge.dequantTQ1Zero(raw, blocks: totalElements / 256, into: &alVals)
                    case .tq2_0: AlBasaltBridge.dequantTQ2Zero(raw, blocks: totalElements / 256, into: &alVals)
                    default: false
                }
            #expect(ok)
            var maxDiff: Float = 0
            for i in 0 ..< totalElements {
                let d = abs(swiftVals[i] - alVals[i])
                if d > maxDiff { maxDiff = d }
            }
            #expect(maxDiff == 0, "\(scheme) al vs Swift maxDiff=\(maxDiff) (expected bit-exact 0)")
        }
    }

    @Test("al argmaxChecked, rmsNorm, moeRouteTopK & ANE proved invariants enforce fail-closed contracts")
    func samplingRmsMoeAndANEGuards() {
        guard AlBasaltBridge.isAvailable else { return }
        #expect(AlBasaltBridge.argmaxChecked([1.0, 5.0, 3.0, -2.0]) == 1)
        #expect(AlBasaltBridge.argmaxChecked([.nan, -.infinity]) == nil)

        var normOut = [Float](repeating: 0, count: 4)
        #expect(AlBasaltBridge.rmsNorm(input: [3.0, 4.0, 0.0, 0.0], weights: [1, 1, 1, 1], into: &normOut))
        #expect(abs(normOut[1] - normOut[0] * (4.0 / 3.0)) < 1e-5)

        let routed = AlBasaltBridge.moeRouteTopK([0.1, 3.5, 2.0, -1.0], topK: 2)
        #expect(routed?.experts == [1, 2])
        #expect((routed?.weights.reduce(0, +) ?? 0) > 0.999)

        #expect(AlBasaltBridge.anePaddedSeqLen(1) == 4)
        #expect(AlBasaltBridge.anePaddedSeqLen(64) == 64)
        #expect(
            AlBasaltBridge.aneValidateGraph(
                blobCount: 16, seqLen: 4, channels: 64, rowStrideBytes: 128, surfaceBytes: 49_152))
        #expect(
            !AlBasaltBridge.aneValidateGraph(
                blobCount: 17, seqLen: 4, channels: 64, rowStrideBytes: 128, surfaceBytes: 49_152))
        #expect(
            !AlBasaltBridge.aneValidateGraph(
                blobCount: 4, seqLen: 1, channels: 64, rowStrideBytes: 128, surfaceBytes: 49_152))
        #expect(AlBasaltBridge.aneSplitProjection(weightBytes: 2_000_000) == 2)
        #expect(AlBasaltBridge.aneCanaryL2Ok(aneOutput: [1.001, 2.0], reference: [1.0, 2.0], maxRelL2: 0.01))
        #expect(!AlBasaltBridge.aneCanaryL2Ok(aneOutput: [.nan, 2.0], reference: [1.0, 2.0], maxRelL2: 0.01))
    }

    @Test("Phase 2 al kernels (A5/A6/A8/U4/U5/U6) match Swift references and enforce proved bounds")
    func phase2ProvedKernelsAndSinkhornParity() throws {
        guard AlBasaltBridge.isAvailable else { return }
        // A6: M1-M6 GPU||ANE roofline
        #expect(AlBasaltBridge.heteroANEShare(chipGeneration: 2, tier: 1, sequenceLength: 1) == 0)
        #expect(abs(AlBasaltBridge.heteroANEShare(chipGeneration: 2, tier: 1, sequenceLength: 512) - 0.625) < 1e-6)
        #expect(abs(AlBasaltBridge.heteroANEShare(chipGeneration: 5, tier: 2, sequenceLength: 512) - 0.180) < 1e-6)
        // A5: 3-flight ring
        #expect(AlBasaltBridge.flightSlotNext(current: 0, flightCount: 3) == 1)
        #expect(AlBasaltBridge.flightSlotNext(current: 2, flightCount: 3) == 0)
        // A8: Neural Conductor advisory envelope
        #expect(AlBasaltBridge.conductorAdvisoryBudget(requested: 128, maxBudget: 64, confidencePermille: 900) == 64)
        #expect(AlBasaltBridge.conductorAdvisoryBudget(requested: 16, maxBudget: 64, confidencePermille: 300) == 0)
        // U4: Neural Reflex bandit
        #expect(AlBasaltBridge.neuralReflexStep(currentK: 2, accepted: 2, drafted: 2, minK: 0, maxK: 8) == 4)
        #expect(AlBasaltBridge.neuralReflexStep(currentK: 4, accepted: 0, drafted: 4, minK: 0, maxK: 8) == 2)
        // U5: SWA layer capacity
        #expect(AlBasaltBridge.swaLayerCapacity(isLocal: true, fullCapacity: 8192, slidingWindow: 1024) == 1024)
        #expect(AlBasaltBridge.swaLayerCapacity(isLocal: false, fullCapacity: 8192, slidingWindow: 1024) == 8192)
        // U6: Sinkhorn-Knopp Birkhoff doubly-stochastic projection parity vs Swift
        let logits: [Float] = [
            0.5, -0.2, 1.1, 0.0,
            -0.7, 0.8, 0.2, -0.1,
            0.3, 0.1, -0.4, 0.9,
            -0.2, 0.4, 0.6, -0.5
        ]
        let alProjected = try #require(AlBasaltBridge.mhcSinkhornProject(logits, size: 4, iterations: 20))
        // Compute independent Swift reference using epsilon slightly != 1e-12 to bypass fast path
        let swiftRef = try HyperConnections.sinkhornProject(logits, size: 4, iterations: 20, epsilon: 1e-11)
        var maxDiff: Float = 0
        for i in 0 ..< 16 { maxDiff = max(maxDiff, abs(alProjected[i] - swiftRef[i])) }
        #expect(maxDiff < 1e-5, "al Sinkhorn vs Swift maxDiff=\(maxDiff)")
        // Verify doubly-stochastic rows & columns sum to 1.0
        for r in 0 ..< 4 {
            let rowSum = (0 ..< 4).reduce(Float(0)) { $0 + alProjected[r * 4 + $1] }
            let colSum = (0 ..< 4).reduce(Float(0)) { $0 + alProjected[$1 * 4 + r] }
            #expect(abs(rowSum - 1.0) < 1e-4)
            #expect(abs(colSum - 1.0) < 1e-4)
        }
    }

    @Test("Phase 3 al Paired-VQ16, QTIP-256st, TP shard partitioner & OECP-1 envelope enforce exact invariants")
    func phase3UltraLowBitTPAndOECP1() throws {
        guard AlBasaltBridge.isAvailable else { return }
        // Paired-VQ16 (42 B -> 32 weights)
        var vq = [UInt8](repeating: 0, count: 42)
        let h1 = Float16(1.0).bitPattern
        vq[0] = UInt8(h1 & 0xFF)
        vq[1] = UInt8(h1 >> 8)
        vq[2] = 127  // +1.0
        vq[3] = UInt8(bitPattern: Int8(-127))  // -1.0
        vq[34] = 0x00  // pairs 0,1 -> entry 0
        var vqOut = [Float](repeating: 0, count: 32)
        #expect(AlBasaltBridge.dequantPairedVQ16(vq, blocks: 1, into: &vqOut))
        #expect(abs(vqOut[0] - 1.0) < 1e-5)
        #expect(abs(vqOut[1] + 1.0) < 1e-5)

        // QTIP-256st (68 B -> 256 weights)
        var qt = [UInt8](repeating: 0, count: 68)
        qt[0] = UInt8(h1 & 0xFF)
        qt[1] = UInt8(h1 >> 8)
        qt[2] = 0x34
        qt[3] = 0x12
        qt[4] = 0xE4
        var qtOut = [Float](repeating: 0, count: 256)
        #expect(AlBasaltBridge.dequantQTIP256(qt, blocks: 1, into: &qtOut))
        let allFinite = qtOut.allSatisfy(\.isFinite)
        #expect(allFinite)

        // Exhaustive non-overlapping TP4 partition of 4096 rows aligned to 32
        var covered = 0
        var prevEnd = 0
        for r in 0 ..< 4 {
            let plan = try TPShardPlan(totalRows: 4096, rank: r, worldSize: 4, alignment: 32)
            #expect(plan.rowRange.lowerBound == prevEnd)
            #expect(plan.rowRange.count % 32 == 0)
            prevEnd = plan.rowRange.upperBound
            covered += plan.rowRange.count
        }
        #expect(covered == 4096)

        // OECP-1 round-trip + SHA-256 tamper rejection
        let env = OECP1ContextEnvelope(
            modelFingerprint: "qwen38-9b",
            tokenCount: 10_752,
            storageName: "kivi4",
            keyPlaneBytes: Data([1, 2, 3, 4]),
            valuePlaneBytes: Data([5, 6, 7, 8]),
            recurrentStateBytes: Data([9, 10]))
        let wire = env.encode()
        let decoded = try OECP1ContextEnvelope.decode(wire)
        #expect(decoded == env)
        var tampered = wire
        tampered[tampered.count / 2] ^= 0xFF
        var rejectedTamper = false
        do {
            _ = try OECP1ContextEnvelope.decode(tampered)
        } catch {
            rejectedTamper = true
        }
        #expect(rejectedTamper)
    }

    @Test("Wave P3 al GGUF header validator, Q4_0/Q8_0 dequant bit-exact parity & TokenSampling.argmax")
    func waveP3GGUFHeaderQ4Q8AndArgmaxParity() throws {
        guard AlBasaltBridge.isAvailable else { return }
        var hdr = [UInt8](repeating: 0, count: 24)
        hdr[0] = 0x47
        hdr[1] = 0x47
        hdr[2] = 0x55
        hdr[3] = 0x46
        hdr[4] = 3
        hdr[8] = 128
        hdr[16] = 32
        #expect(AlBasaltBridge.validateGGUFHeader(hdr))
        hdr[4] = 99
        #expect(!AlBasaltBridge.validateGGUFHeader(hdr))

        for scheme in [QuantisationScheme.q4_0, .q8_0] {
            let total = 256
            let bytes = try scheme.byteCount(forElements: total)
            var raw = [UInt8](repeating: 0, count: bytes)
            let h = Float16(0.25).bitPattern
            let blkSize = scheme == .q4_0 ? 18 : 34
            for b in 0 ..< (total / 32) {
                raw[b * blkSize] = UInt8(h & 0xFF)
                raw[b * blkSize + 1] = UInt8(h >> 8)
                for j in 2 ..< blkSize { raw[b * blkSize + j] = UInt8((b * 17 + j * 13) & 0xFF) }
            }
            let shape = try TensorShape([total, 1])
            let desc = try TensorDescriptor(name: "t", shape: shape, quantisation: scheme, dataOffset: 0)
            let view = try TensorView(descriptor: desc, bytes: Data(raw))
            var swiftOut = MutableTensor(dataType: .float32, shape: shape)
            try BlockDequantiser.dequantise(view, into: &swiftOut)
            let swiftVals = try swiftOut.toFloat32Array()

            var alVals = [Float](repeating: 0, count: total)
            let ok =
                scheme == .q4_0
                ? AlBasaltBridge.dequantQ4Zero(raw, blocks: total / 32, into: &alVals)
                : AlBasaltBridge.dequantQ8Zero(raw, blocks: total / 32, into: &alVals)
            #expect(ok)
            for i in 0 ..< total { #expect(swiftVals[i] == alVals[i]) }
        }

        // TokenSampling.argmax now runs through proved al_basalt_argmax_checked_f32
        #expect(SamplingPolicy.argmax([-1.0, 4.5, 4.5, 2.0]) == 1)
        #expect(SamplingPolicy.argmax([.nan, -.infinity, .nan]) == 0)

        // Wave P4: Q4_K & Q6_K bit-exact parity via CAlBasalt
        for scheme in [QuantisationScheme.q4_K, .q6_K] {
            let total = 512
            let bytes = try scheme.byteCount(forElements: total)
            var raw = [UInt8](repeating: 0, count: bytes)
            let h = Float16(0.125).bitPattern
            let blkSize = scheme == .q4_K ? 144 : 210
            for b in 0 ..< (total / 256) {
                for j in 0 ..< blkSize { raw[b * blkSize + j] = UInt8((b * 29 + j * 11) & 0xFF) }
                if scheme == .q4_K {
                    raw[b * blkSize] = UInt8(h & 0xFF)
                    raw[b * blkSize + 1] = UInt8(h >> 8)
                    raw[b * blkSize + 2] = UInt8(h & 0xFF)
                    raw[b * blkSize + 3] = UInt8(h >> 8)
                } else {
                    raw[b * blkSize + 208] = UInt8(h & 0xFF)
                    raw[b * blkSize + 209] = UInt8(h >> 8)
                }
            }
            let shape = try TensorShape([total, 1])
            let desc = try TensorDescriptor(name: "k", shape: shape, quantisation: scheme, dataOffset: 0)
            let view = try TensorView(descriptor: desc, bytes: Data(raw))
            var bdOut = MutableTensor(dataType: .float32, shape: shape)
            try BlockDequantiser.dequantise(view, into: &bdOut)
            let bdVals = try bdOut.toFloat32Array()

            var alVals = [Float](repeating: 0, count: total)
            let ok =
                scheme == .q4_K
                ? AlBasaltBridge.dequantQ4K(raw, blocks: total / 256, into: &alVals)
                : AlBasaltBridge.dequantQ6K(raw, blocks: total / 256, into: &alVals)
            #expect(ok)
            for i in 0 ..< total { #expect(bdVals[i] == alVals[i]) }
        }

        // Wave P7: proved FWHT involution (FWHT(FWHT(x)) == n * x)
        let orig: [Float] = (0 ..< 128).map { Float($0 - 64) * 0.25 }
        var vec = orig
        #expect(AlBasaltBridge.fwhtInPlace(&vec))
        #expect(AlBasaltBridge.fwhtInPlace(&vec))
        for i in 0 ..< 128 {
            #expect(abs(vec[i] - orig[i] * 128.0) < 1e-3)
        }

        // Single-proxy CRC32C (RFC 3720), constant-time BLAKE3 & 128-bit hw.optional.arm.caps ISA detection
        #expect(AlBasaltBridge.crc32c(Array("123456789".utf8)) == 0xE306_9283)
        let b3Empty = try #require(AlBasaltBridge.blake3Hash([]))
        #expect(b3Empty.count == 32)
        #expect(b3Empty[0] == 0xAF && b3Empty[1] == 0x13 && b3Empty[2] == 0x49 && b3Empty[3] == 0xB9)
        let cluster = AlBasaltBridge.detectedISACluster()
        #expect(cluster >= 1 && cluster <= 11, "expected detected Apple Silicon ISA cluster, got \(cluster)")

        // Wave P9 hardware intrinsics: SDOT Q8xQ8 & Q4xQ8, I8MM SMMLA, FHM FP16 dot, BF16 BFDOT, TBL4 LUT64 & HW SHA-256
        var q8 = [UInt8](repeating: 0, count: 34)
        let h1 = Float16(1.0).bitPattern
        q8[0] = UInt8(h1 & 0xFF)
        q8[1] = UInt8(h1 >> 8)
        for i in 2 ..< 34 { q8[i] = 2 }
        let sdotVal = try #require(AlBasaltBridge.dotQ8ZeroQ8Zero(q8, q8, blocks: 1))
        #expect(abs(sdotVal - 128.0) < 1e-3)

        let smmla = try #require(
            AlBasaltBridge.gemmI8Smmla2x2(
                aRow0: [UInt8](repeating: 1, count: 16), aRow1: [UInt8](repeating: 2, count: 16),
                bRow0: [UInt8](repeating: 3, count: 16), bRow1: [UInt8](repeating: 4, count: 16),
                kCols: 16))
        #expect(smmla == [48, 64, 96, 128])

        var fp16Bytes = [UInt8](repeating: 0, count: 16)
        for i in 0 ..< 8 {
            let b = Float16(2.0).bitPattern
            fp16Bytes[i * 2] = UInt8(b & 0xFF)
            fp16Bytes[i * 2 + 1] = UInt8(b >> 8)
        }
        let fhmDot = try #require(AlBasaltBridge.dotF16Packed(fp16Bytes, fp16Bytes, count: 8))
        #expect(abs(fhmDot - 32.0) < 1e-3)

        let lutTable = (0 ..< 64).map { UInt8(200 - $0) }
        let lutIdx: [UInt8] = [0, 15, 32, 63, 64, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        var lutOut = [UInt8](repeating: 0, count: 16)
        #expect(AlBasaltBridge.lut64(table64: lutTable, indices: lutIdx, count: 16, into: &lutOut))
        #expect(lutOut[0] == 200 && lutOut[3] == 137 && lutOut[4] == 0)

        // NIST SHA-256("abc") = ba7816bf 8f01cfea ...
        let shaAbc = try #require(AlBasaltBridge.sha256(Array("abc".utf8)))
        #expect(shaAbc[0] == 0xBA && shaAbc[1] == 0x78 && shaAbc[2] == 0x16 && shaAbc[3] == 0xBF)
    }
}
