import AemiKernel
public import BasaltCore
public import Foundation

/// Thread-safe process-wide ANE compilation budget tracker guarding against Apple's ~119-compiles-per-process
/// `_ANEInMemoryModel` / `ANECompilerService` resource cliff (`Orion` C18).
///
/// Full compilations increment `compileCount`; Orion Delta Compilation reloads (`unload -> patch BLOBFILE ->
/// reload`) increment `deltaReloadCount` **without** consuming a compile slot.
public final class ANECompileBudget: Sendable {
    public static let shared = ANECompileBudget()
    public static let warningThreshold = 100
    public static let hardLimit = 115

    private struct State: Sendable {
        var compiles: Int = 0
        var deltaReloads: Int = 0
    }

    private let state = Lock(State())
    public let warningThreshold: Int
    public let hardLimit: Int

    public init(
        warningThreshold: Int = ANECompileBudget.warningThreshold,
        hardLimit: Int = ANECompileBudget.hardLimit
    ) {
        self.warningThreshold = Swift.max(1, warningThreshold)
        self.hardLimit = Swift.max(self.warningThreshold, hardLimit)
    }

    public var compileCount: Int { state.withLock(\.compiles) }
    public var deltaReloadCount: Int { state.withLock(\.deltaReloads) }
    public var remainingCompiles: Int { Swift.max(0, hardLimit - compileCount) }
    public var canCompileInProcess: Bool { compileCount < hardLimit }
    public var isNearLimit: Bool { compileCount >= warningThreshold }

    @discardableResult
    public func recordCompile() -> Bool {
        state.withLock { s in
            guard s.compiles < hardLimit else { return false }
            s.compiles += 1
            return true
        }
    }

    public func recordDeltaReload() {
        state.withLock { $0.deltaReloads += 1 }
    }

    public func resetForTesting() {
        state.withLock {
            $0.compiles = 0
            $0.deltaReloads = 0
        }
    }
}

/// Errors thrown by `ANEDeltaWeightPatcher` when validating or patching a `MILBlob` (`ANEWeightsBlob`).
public enum ANEDeltaPatchError: Error, Sendable, Equatable {
    case invalidHeaderOffset(UInt64)
    case invalidMagic(expected: UInt32, actual: UInt32)
    case byteCountMismatch(expected: Int, actual: Int)
    case outOfBounds(offset: Int, length: Int, totalBytes: Int)
    case atomicWriteFailed(String)
}

/// Orion Delta Compilation in-place `MILBlob` (`ANEWeightsBlob`) weight patcher.
///
/// Validates the 64-byte per-tensor chunk header (`offset >= 64`, `0xDEADBEEF` magic, `u64` byte length,
/// `u64` data offset) and patches FP16/INT8/INT4 weight slices directly so `unload -> patch -> reload`
/// updates weights ~8.5× faster than full recompilation while burning **0** compile slots.
public enum ANEDeltaWeightPatcher {
    public struct ChunkHeader: Sendable, Equatable {
        public let headerOffset: UInt64
        public let magic: UInt32
        public let dtypeOrVersion: UInt32
        public let byteCount: UInt64
        public let dataOffset: UInt64
    }

    public static func readChunkHeader(
        in blob: Data, at headerOffset: UInt64
    ) throws(ANEDeltaPatchError) -> ChunkHeader {
        guard headerOffset >= UInt64(ANEWeightsBlob.headerTableOffset),
            headerOffset <= UInt64(Int.max)
        else { throw .invalidHeaderOffset(headerOffset) }
        let off = Int(headerOffset)
        guard off + ANEWeightsBlob.headerStride <= blob.count else {
            throw .outOfBounds(offset: off, length: ANEWeightsBlob.headerStride, totalBytes: blob.count)
        }
        let magic = readLE32(blob, at: off)
        guard magic == ANEWeightsBlob.magic else {
            throw .invalidMagic(expected: ANEWeightsBlob.magic, actual: magic)
        }
        let byteCount = readLE64(blob, at: off + 8)
        let dataOffset = readLE64(blob, at: off + 16)
        guard byteCount <= UInt64(Int.max), dataOffset <= UInt64(Int.max) else {
            throw .outOfBounds(offset: off, length: ANEWeightsBlob.headerStride, totalBytes: blob.count)
        }
        let (dOff, dLen) = (Int(dataOffset), Int(byteCount))
        guard dOff >= ANEWeightsBlob.headerTableOffset, dOff <= blob.count - dLen else {
            throw .outOfBounds(offset: dOff, length: dLen, totalBytes: blob.count)
        }
        return ChunkHeader(
            headerOffset: headerOffset, magic: magic, dtypeOrVersion: readLE32(blob, at: off + 4),
            byteCount: byteCount, dataOffset: dataOffset)
    }

    public static func patchInPlace(
        blob: inout Data, headerOffset: UInt64, replacement: Data
    ) throws(ANEDeltaPatchError) {
        let header = try readChunkHeader(in: blob, at: headerOffset)
        let expected = Int(header.byteCount)
        guard replacement.count == expected else {
            throw .byteCountMismatch(expected: expected, actual: replacement.count)
        }
        let start = Int(header.dataOffset)
        blob.replaceSubrange(start ..< (start + expected), with: replacement)
    }

    public static func patchBlobFileAtomically(
        at blobURL: URL,
        patches: [(headerOffset: UInt64, replacement: Data)],
        budget: ANECompileBudget = .shared
    ) throws(ANEDeltaPatchError) {
        var data: Data
        do { data = try Data(contentsOf: blobURL) } catch {
            throw .atomicWriteFailed("read failed: \(error.localizedDescription)")
        }
        for patch in patches {
            try patchInPlace(blob: &data, headerOffset: patch.headerOffset, replacement: patch.replacement)
        }
        let staging = blobURL.deletingLastPathComponent()
            .appendingPathComponent(".delta-\(UUID().uuidString).bin")
        do {
            try data.write(to: staging, options: .atomic)
            _ = try FileManager.default.replaceItemAt(blobURL, withItemAt: staging)
        } catch {
            try? FileManager.default.removeItem(at: staging)
            throw .atomicWriteFailed("atomic replace failed: \(error.localizedDescription)")
        }
        budget.recordDeltaReload()
    }

    private static func readLE32(_ data: Data, at offset: Int) -> UInt32 {
        var value: UInt32 = 0
        for i in 0 ..< 4 { value |= UInt32(data[offset + i]) << (8 * i) }
        return value
    }

    private static func readLE64(_ data: Data, at offset: Int) -> UInt64 {
        var value: UInt64 = 0
        for i in 0 ..< 8 { value |= UInt64(data[offset + i]) << (8 * i) }
        return value
    }
}

/// Orion **LoRA-as-IOSurface-Input** MIL generator & reference evaluator:
/// computes `Y = conv1x1(x, W) + alpha * (B @ (A @ x))` where frozen base weights `W` live in `BLOBFILE`
/// while dynamic LoRA adapters `A` (`[1, rank, 1, inC]`) and `B` (`[1, outC, 1, rank]`) are passed as
/// runtime `IOSurface` inputs — enabling zero-recompile adapter hot-swapping across requests.
public enum ANEHotSwapLoRA {
    public struct Spec: Sendable, Equatable {
        public let inputChannels: Int
        public let outputChannels: Int
        public let rank: Int
        public let sequenceLength: Int
        public let alpha: Float
        public var paddedSequenceLength: Int { ANEFullTransformer.paddedDecodeSequenceWidth(sequenceLength) }

        public init(inputChannels: Int, outputChannels: Int, rank: Int, sequenceLength: Int, alpha: Float) {
            self.inputChannels = inputChannels
            self.outputChannels = outputChannels
            self.rank = rank
            self.sequenceLength = sequenceLength
            self.alpha = alpha
        }
    }

    private struct LoRASymbols {
        let a: String
        let b: String
        let x: String
        let w: String
    }

    public static func buildProgram(spec: Spec, baseWeightsFP16: Data) throws(EngineError) -> MILProgram {
        let (inC, outC, rank) = (spec.inputChannels, spec.outputChannels, spec.rank)
        let seq = spec.paddedSequenceLength
        guard inC >= 1, outC >= 1, rank >= 1, baseWeightsFP16.count == outC * inC * 2 else {
            throw EngineError.invalidShape(dimensions: [outC, inC, rank, seq])
        }
        let blob = ANEWeightsBlob(constants: [("base_w", baseWeightsFP16)])
        guard let wOff = blob.headerOffset(of: "base_w") else {
            throw EngineError.invalidShape(dimensions: [outC, inC])
        }
        var emitter = MILEmitter()
        let syms = LoRASymbols(
            a: emitter.symbols.identifier(for: "lora_a"),
            b: emitter.symbols.identifier(for: "lora_b"),
            x: emitter.symbols.identifier(for: "x"),
            w: emitter.symbols.identifier(for: "base_w"))
        emitter.blobConstant(identifier: syms.w, dimensions: [outC, inC, 1, 1], headerOffset: wOff)
        let outSym = try emitLoRABody(&emitter, spec: spec, seq: seq, syms: syms)
        let inputs: [MILBinding] = [
            MILBinding(name: "lora_a", milIdentifier: syms.a, layout: .channelSequence(channels: rank, sequence: inC)),
            MILBinding(
                name: "lora_b", milIdentifier: syms.b, layout: .channelSequence(channels: outC, sequence: rank)),
            MILBinding(name: "x", milIdentifier: syms.x, layout: .channelSequence(channels: inC, sequence: seq))
        ]
        let outputs: [MILBinding] = [
            MILBinding(name: "y", milIdentifier: outSym, layout: .channelSequence(channels: outC, sequence: seq))
        ]
        let sig = inputs.map { "\($0.layout.milType) \($0.milIdentifier)" }
        return MILProgram(
            text: emitter.program(signature: sig, returns: [outSym]),
            weights: blob.bytes, inputs: inputs, outputs: outputs)
    }

    private static func emitLoRABody(
        _ emitter: inout MILEmitter, spec: Spec, seq: Int, syms: LoRASymbols
    ) throws(EngineError) -> String {
        let (inC, outC, rank) = (spec.inputChannels, spec.outputChannels, spec.rank)
        let strides = emitter.int32VectorConstant([1, 1], stem: "st")
        let padType = emitter.stringConstant("valid", stem: "pt")
        let pad = emitter.int32VectorConstant([0, 0, 0, 0], stem: "pd")
        let dilations = emitter.int32VectorConstant([1, 1], stem: "dl")
        let groups = emitter.int32Constant(1, stem: "g1")
        let trFalse = emitter.boolConstant(false, stem: "trf")
        let sqAxes = emitter.int32VectorConstant([0, 2], stem: "sq")
        let scaleSym = try emitter.floatConstant(spec.alpha, type: "fp16", stem: "lora_alpha")

        let baseOut = emitter.symbols.temporary("base_y")
        emitter.operation(
            "conv", result: baseOut, dimensions: [1, outC, 1, seq],
            arguments: [
                ("dilations", dilations), ("groups", groups), ("pad", pad),
                ("pad_type", padType), ("strides", strides), ("weight", syms.w), ("x", syms.x)
            ])
        let x2 = emitter.symbols.temporary("x2")
        emitter.operation("squeeze", result: x2, dimensions: [inC, seq], arguments: [("axes", sqAxes), ("x", syms.x)])
        let a2 = emitter.symbols.temporary("a2")
        emitter.operation("squeeze", result: a2, dimensions: [rank, inC], arguments: [("axes", sqAxes), ("x", syms.a)])
        let b2 = emitter.symbols.temporary("b2")
        emitter.operation("squeeze", result: b2, dimensions: [outC, rank], arguments: [("axes", sqAxes), ("x", syms.b)])
        let mid = emitter.symbols.temporary("lora_h")
        emitter.operation(
            "matmul", result: mid, dimensions: [rank, seq],
            arguments: [("transpose_x", trFalse), ("transpose_y", trFalse), ("x", a2), ("y", x2)])
        let d2 = emitter.symbols.temporary("lora_d2")
        emitter.operation(
            "matmul", result: d2, dimensions: [outC, seq],
            arguments: [("transpose_x", trFalse), ("transpose_y", trFalse), ("x", b2), ("y", mid)])
        let d4 = emitter.symbols.temporary("lora_d4")
        emitter.operation(
            "expand_dims", result: d4, dimensions: [1, outC, 1, seq], arguments: [("axes", sqAxes), ("x", d2)])
        let scaled = emitter.symbols.temporary("lora_s")
        emitter.operation(
            "mul", result: scaled, dimensions: [1, outC, 1, seq], arguments: [("x", d4), ("y", scaleSym)])
        let outSym = emitter.symbols.identifier(for: "y")
        emitter.operation(
            "add", result: outSym, dimensions: [1, outC, 1, seq], arguments: [("x", baseOut), ("y", scaled)])
        return outSym
    }

    public static func evaluateReference(
        spec: Spec, x: [Float], w: [Float], a: [Float], b: [Float]
    ) -> [Float] {
        let (inC, outC, rank) = (spec.inputChannels, spec.outputChannels, spec.rank)
        let seq = spec.sequenceLength
        var mid = [Float](repeating: 0, count: rank * seq)
        for r in 0 ..< rank {
            for s in 0 ..< seq {
                var acc: Float = 0
                for c in 0 ..< inC { acc += a[r * inC + c] * x[c * seq + s] }
                mid[r * seq + s] = acc
            }
        }
        var y = [Float](repeating: 0, count: outC * seq)
        for o in 0 ..< outC {
            for s in 0 ..< seq {
                var baseAcc: Float = 0
                for c in 0 ..< inC { baseAcc += w[o * inC + c] * x[c * seq + s] }
                var loraAcc: Float = 0
                for r in 0 ..< rank { loraAcc += b[o * rank + r] * mid[r * seq + s] }
                y[o * seq + s] = baseAcc + spec.alpha * loraAcc
            }
        }
        return y
    }
}
