import BasaltCore
import Foundation
import Testing

@testable import BasaltANE

/// Regression tests for Wave P2-2 (`t99`):
/// - `ANECompileBudget` tracking (~119-compile daemon cliff; delta reloads burn 0 compile slots)
/// - `ANEDeltaWeightPatcher` in-place + atomic `MILBlob` weight patching & bounds/magic rejection
/// - `ANEHotSwapLoRA` LoRA-as-IOSurface-Input MIL generation (`S >= 4`, dynamic `lora_a`/`lora_b` inputs)
///   and exact numerical parity (`Y = W @ X + alpha * (B @ (A @ X))`)
@Suite("Wave P2-2 Orion Delta Compilation & Hot-Swap LoRA-as-IOSurface")
struct WaveP2DeltaAndLoRATests {
    @Test("ANECompileBudget caps full compiles at 115 while delta reloads consume 0 compile slots")
    func compileBudgetAndDeltaReloads() {
        let budget = ANECompileBudget(warningThreshold: 100, hardLimit: 115)
        #expect(budget.canCompileInProcess)
        #expect(!budget.isNearLimit)
        #expect(budget.remainingCompiles == 115)

        for _ in 0 ..< 100 {
            #expect(budget.recordCompile())
        }
        #expect(budget.isNearLimit)
        #expect(budget.canCompileInProcess)
        #expect(budget.remainingCompiles == 15)

        // Delta reloads must NOT burn in-process compile slots.
        for _ in 0 ..< 50 {
            budget.recordDeltaReload()
        }
        #expect(budget.deltaReloadCount == 50)
        #expect(budget.compileCount == 100)
        #expect(budget.remainingCompiles == 15)

        for _ in 0 ..< 15 {
            #expect(budget.recordCompile())
        }
        #expect(!budget.canCompileInProcess)
        #expect(budget.remainingCompiles == 0)
        #expect(!budget.recordCompile())

        budget.resetForTesting()
        #expect(budget.compileCount == 0 && budget.deltaReloadCount == 0 && budget.canCompileInProcess)
    }

    @Test("ANEDeltaWeightPatcher patches ANEWeightsBlob payloads cleanly and rejects invalid patches")
    func deltaWeightPatcherRoundTripAndGuards() throws {
        let w0 = Data(repeating: 0x11, count: 64)
        let w1 = Data(repeating: 0x22, count: 128)
        let blob = ANEWeightsBlob(constants: [("w0", w0), ("w1", w1)])
        let off0 = try #require(blob.headerOffset(of: "w0"))
        let off1 = try #require(blob.headerOffset(of: "w1"))

        let hdr0 = try ANEDeltaWeightPatcher.readChunkHeader(in: blob.bytes, at: off0)
        let hdr1 = try ANEDeltaWeightPatcher.readChunkHeader(in: blob.bytes, at: off1)
        #expect(hdr0.magic == ANEWeightsBlob.magic && hdr0.byteCount == 64)
        #expect(hdr1.magic == ANEWeightsBlob.magic && hdr1.byteCount == 128)

        // Patch w1 in place and verify w0 is untouched while w1 carries exact replacement bytes.
        var mutable = blob.bytes
        let newW1 = Data((0 ..< 128).map { UInt8(($0 * 7) & 0xFF) })
        try ANEDeltaWeightPatcher.patchInPlace(blob: &mutable, headerOffset: off1, replacement: newW1)

        let d0Start = Int(hdr0.dataOffset)
        let d1Start = Int(hdr1.dataOffset)
        #expect(mutable[d0Start ..< (d0Start + 64)] == w0)
        #expect(mutable[d1Start ..< (d1Start + 128)] == newW1)

        // Length mismatch, invalid offset (< 64), out-of-bounds offset, and bad magic are cleanly rejected.
        #expect(throws: ANEDeltaPatchError.byteCountMismatch(expected: 128, actual: 64)) {
            try ANEDeltaWeightPatcher.patchInPlace(
                blob: &mutable, headerOffset: off1, replacement: Data(repeating: 0xFF, count: 64))
        }
        #expect(throws: ANEDeltaPatchError.invalidHeaderOffset(0)) {
            try ANEDeltaWeightPatcher.patchInPlace(blob: &mutable, headerOffset: 0, replacement: w0)
        }
        #expect(throws: ANEDeltaPatchError.self) {
            try ANEDeltaWeightPatcher.patchInPlace(
                blob: &mutable, headerOffset: UInt64(mutable.count + 64), replacement: w0)
        }
        var corrupt = blob.bytes
        corrupt[Int(off0)] ^= 0xFF
        #expect(throws: ANEDeltaPatchError.self) {
            try ANEDeltaWeightPatcher.patchInPlace(blob: &corrupt, headerOffset: off0, replacement: w0)
        }

        // Atomic file patching updates weight.bin on disk and increments deltaReloadCount (not compileCount).
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-delta-patch-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let fileURL = dir.appendingPathComponent("weight.bin")
        try blob.bytes.write(to: fileURL)

        let budget = ANECompileBudget()
        let newW0 = Data(repeating: 0xAB, count: 64)
        try ANEDeltaWeightPatcher.patchBlobFileAtomically(
            at: fileURL, patches: [(headerOffset: off0, replacement: newW0)], budget: budget)
        let reloaded = try Data(contentsOf: fileURL)
        #expect(reloaded[d0Start ..< (d0Start + 64)] == newW0)
        #expect(reloaded[d1Start ..< (d1Start + 128)] == w1)
        #expect(budget.deltaReloadCount == 1 && budget.compileCount == 0)
    }

    @Test("ANEHotSwapLoRA emits A and B as IOSurface graph inputs with S >= 4 and matches reference math")
    func hotSwapLoRAMILAndNumericalParity() throws {
        // Request S = 1 decode -> must pad spatial dimension to S_pad = 4!
        let spec = ANEHotSwapLoRA.Spec(
            inputChannels: 8, outputChannels: 6, rank: 2, sequenceLength: 1, alpha: 0.5)
        #expect(spec.paddedSequenceLength == 4)

        let baseWeightsFP16 = Data(repeating: 0x3C, count: 6 * 8 * 2)
        let program = try ANEHotSwapLoRA.buildProgram(spec: spec, baseWeightsFP16: baseWeightsFP16)

        // Alphabetical UTF-8 surface binding order: lora_a, lora_b, x (all dynamic IOSurface inputs!).
        #expect(program.inputs.map(\.name) == ["lora_a", "lora_b", "x"])
        #expect(program.inputs[0].layout.milDimensions == [1, 2, 1, 8])
        #expect(program.inputs[1].layout.milDimensions == [1, 6, 1, 2])
        #expect(program.inputs[2].layout.milDimensions == [1, 8, 1, 4])
        #expect(program.outputs.map(\.name) == ["y"])
        #expect(program.outputs[0].layout.milDimensions == [1, 6, 1, 4])

        // Only `base_w` is baked as a BLOBFILE constant; `lora_a` and `lora_b` are dynamic graph inputs.
        #expect(program.text.contains("tensor<fp16, [1, 2, 1, 8]>"))
        #expect(program.text.contains("tensor<fp16, [1, 6, 1, 2]>"))
        #expect(program.text.contains("tensor<fp16, [1, 8, 1, 4]>"))
        #expect(program.text.components(separatedBy: "BLOBFILE").count == 2)  // exactly 1 occurrence
        #expect(program.text.contains("conv("))
        #expect(program.text.contains("matmul("))

        // Numerical parity: Y = W @ X + alpha * (B @ (A @ X)) vs direct manual expansion.
        let numSpec = ANEHotSwapLoRA.Spec(
            inputChannels: 4, outputChannels: 3, rank: 2, sequenceLength: 4, alpha: 0.5)
        let x: [Float] = (0 ..< 16).map { Float($0 + 1) * 0.1 }
        let w: [Float] = (0 ..< 12).map { Float(($0 % 5) - 2) * 0.25 }
        let a: [Float] = [1, 0, -1, 0.5, 0.5, -0.5, 0, 1]
        let b: [Float] = [0.5, -0.25, 1.0, 0.5, -0.75, 0.25]

        let y = ANEHotSwapLoRA.evaluateReference(spec: numSpec, x: x, w: w, a: a, b: b)
        let yZeroAdapter = ANEHotSwapLoRA.evaluateReference(
            spec: numSpec, x: x, w: w, a: [Float](repeating: 0, count: 8), b: b)

        // With zero A, LoRA branch vanishes cleanly; with non-zero A/B, verify exact manual sum at every entry.
        for o in 0 ..< 3 {
            for s in 0 ..< 4 {
                var base: Float = 0
                for c in 0 ..< 4 { base += w[o * 4 + c] * x[c * 4 + s] }
                var delta: Float = 0
                for r in 0 ..< 2 {
                    var ax: Float = 0
                    for c in 0 ..< 4 { ax += a[r * 4 + c] * x[c * 4 + s] }
                    delta += b[o * 2 + r] * ax
                }
                let expected = base + 0.5 * delta
                #expect(Swift.abs(yZeroAdapter[o * 4 + s] - base) < 1e-6)
                #expect(Swift.abs(y[o * 4 + s] - expected) < 1e-6)
            }
        }
    }
}
