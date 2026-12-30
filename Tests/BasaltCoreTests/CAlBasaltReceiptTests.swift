import BasaltCore
import Foundation
import Testing

@Suite("BSV-P0-b — CAlBasalt FFI Fail-Closed Bounds, Exact outLen & XCFramework Receipt")
struct CAlBasaltReceiptTests {
    @Test("AlBasaltBridge fails closed on Int.max and oversized inputs instead of silently clamping")
    func oversizedInputsFailClosed() {
        #expect(AlBasaltBridge.anePaddedSeqLen(Int.max) == 0)
        #expect(AlBasaltBridge.anePaddedSeqLen(Int.min) == 0)
        #expect(
            !AlBasaltBridge.aneValidateGraph(
                blobCount: 1, seqLen: Int.max, channels: 64, rowStrideBytes: 128, surfaceBytes: 65_536))
        #expect(
            !AlBasaltBridge.aneValidateGraph(
                blobCount: Int.max, seqLen: 16, channels: 64, rowStrideBytes: 128, surfaceBytes: 65_536))
        #expect(AlBasaltBridge.heteroANEShare(chipGeneration: Int.max, tier: 1, sequenceLength: 64) == 0)
        #expect(AlBasaltBridge.heteroANEShare(chipGeneration: 2, tier: 1, sequenceLength: Int.max) == 0)
        #expect(AlBasaltBridge.flightSlotNext(current: Int.max, flightCount: 3) == 0)
        #expect(AlBasaltBridge.flightSlotNext(current: 0, flightCount: Int.max) == 0)
        #expect(AlBasaltBridge.conductorAdvisoryBudget(requested: Int.max, maxBudget: 64, confidencePermille: 900) == 0)
        #expect(AlBasaltBridge.neuralReflexStep(currentK: Int.max, accepted: 2, drafted: 2) == 0)
        #expect(AlBasaltBridge.swaLayerCapacity(isLocal: true, fullCapacity: Int.max, slidingWindow: 1024) == 0)
        #expect(AlBasaltBridge.tpShardRange(totalRows: Int.max, rank: 0, worldSize: 2) == 0 ..< 0)

        var smallOut = [Float](repeating: 0, count: 64)
        let smallRaw = [UInt8](repeating: 0, count: 64)
        #expect(!AlBasaltBridge.dequantMXFP4(smallRaw, blocks: Int.max, into: &smallOut))
        #expect(!AlBasaltBridge.dequantNVFP4(smallRaw, blocks: Int.max, into: &smallOut))
        #expect(!AlBasaltBridge.dequantTQ1Zero(smallRaw, blocks: Int.max, into: &smallOut))
        #expect(!AlBasaltBridge.dequantTQ2Zero(smallRaw, blocks: Int.max, into: &smallOut))
        #expect(!AlBasaltBridge.dequantQ4Zero(smallRaw, blocks: Int.max, into: &smallOut))
        #expect(!AlBasaltBridge.dequantQ8Zero(smallRaw, blocks: Int.max, into: &smallOut))
        #expect(!AlBasaltBridge.dequantQ4K(smallRaw, blocks: Int.max, into: &smallOut))
        #expect(!AlBasaltBridge.dequantQ6K(smallRaw, blocks: Int.max, into: &smallOut))
        #expect(!AlBasaltBridge.dequantPairedVQ16(smallRaw, blocks: Int.max, into: &smallOut))
        #expect(!AlBasaltBridge.dequantQTIP256(smallRaw, blocks: Int.max, into: &smallOut))
        #expect(AlBasaltBridge.dotQ8ZeroQ8Zero(smallRaw, smallRaw, blocks: Int.max) == nil)
        #expect(AlBasaltBridge.dotQ4ZeroQ8Zero(smallRaw, smallRaw, blocks: Int.max) == nil)
        #expect(AlBasaltBridge.dotF16Packed(smallRaw, smallRaw, count: Int.max) == nil)
        #expect(AlBasaltBridge.dotBF16Packed(smallRaw, smallRaw, count: Int.max) == nil)
        #expect(AlBasaltBridge.mhcSinkhornProject([1, 0, 0, 1], size: Int.max, iterations: 10) == nil)
    }

    @Test("CAlBasalt FFI verifies exact expected outLen without touching trailing scratch capacity")
    func exactOutLenAndScratchGuard() {
        guard AlBasaltBridge.isAvailable else { return }

        // Oversized destination buffer with canary sentinel past `expected` (`32`).
        let sentinel: Float = -999.25
        var out = [Float](repeating: sentinel, count: 40)
        var raw = [UInt8](repeating: 0, count: 24)
        raw[0] = 127  // E8M0 scale = 0.5
        #expect(AlBasaltBridge.dequantMXFP4(raw, blocks: 1, into: &out))
        for i in 32 ..< 40 {
            #expect(out[i] == sentinel, "FFI must not write past expected 32-element prefix")
        }

        // RMSNorm with oversized output buffer checks exact `outLen == input.count`.
        var normOut = [Float](repeating: sentinel, count: 8)
        #expect(AlBasaltBridge.rmsNorm(input: [3, 4, 0, 0], weights: [1, 1, 1, 1, 9, 9], into: &normOut))
        for i in 4 ..< 8 { #expect(normOut[i] == sentinel) }

        // LUT64 with oversized output buffer checks exact `outLen == count`.
        let table = (0 ..< 64).map { UInt8($0 * 2) }
        var lutOut = [UInt8](repeating: 0xAA, count: 16)
        #expect(AlBasaltBridge.lut64(table64: table, indices: [1, 2, 3, 4], count: 4, into: &lutOut))
        #expect(Array(lutOut.prefix(4)) == [2, 4, 6, 8])
        #expect(lutOut[4] == 0xAA)

        // BLAKE3 & SHA-256 return exact 32-byte digests.
        #expect(AlBasaltBridge.blake3Hash([])?.count == 32)
        #expect(AlBasaltBridge.sha256([])?.count == 32)
    }

    @Test("CAlBasalt.xcframework.receipt.json is valid and records all required artifacts")
    func xcframeworkReceiptSchemaValid() throws {
        // Resolve package root relative to this test file (`Tests/BasaltCoreTests/CAlBasaltReceiptTests.swift`).
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let receiptURL = root.appendingPathComponent("Artifacts/CAlBasalt.xcframework.receipt.json")
        let data = try Data(contentsOf: receiptURL)
        struct Receipt: Decodable {
            let schemaVersion: Int
            let artifact: String
            let alVersion: String
            let sources: [String: String]
            let slices: [String: String]
            let headers: [String: String]
        }
        let receipt = try JSONDecoder().decode(Receipt.self, from: data)
        #expect(receipt.schemaVersion == 1)
        #expect(!receipt.alVersion.isEmpty)
        #expect(receipt.sources.count >= 2)
        #expect(receipt.slices.count == 3)
        #expect(receipt.headers.count == 3)

        // Verify every recorded file exists and its SHA-256 digest matches the receipt bit-for-bit!
        if AlBasaltBridge.isAvailable {
            for (relPath, expectedHex) in receipt.sources.merging(receipt.slices, uniquingKeysWith: { a, _ in a })
                .merging(receipt.headers, uniquingKeysWith: { a, _ in a })
            {
                let fileData = try Data(contentsOf: root.appendingPathComponent(relPath))
                let digest = try #require(AlBasaltBridge.sha256(Array(fileData)))
                let actualHex =
                    digest.map { byte in
                        let hi = byte >> 4
                        let lo = byte & 0x0F
                        let hex: [Character] = [
                            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "a", "b", "c", "d", "e", "f"
                        ]
                        return "\(hex[Int(hi)])\(hex[Int(lo)])"
                    }
                    .joined()
                #expect(actualHex == expectedHex, "SHA-256 mismatch for \(relPath)")
            }
        }
    }
}
