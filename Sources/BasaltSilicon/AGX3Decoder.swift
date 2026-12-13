/// Typed operand detail extracted from a decoded AGX3 (Apple G15+ / M3+) instruction.
public enum AGX3OperandDetail: Sendable, Equatable {
    case binaryFloatReg(op: AGX3Instruction.FloatOp, srcA: UInt8, srcB: UInt8, negateSrcB: Bool)
    case floatImmediate(Float)
    case bitwise(op: AGX3Instruction.BitwiseOp, srcA: UInt8, srcB: UInt8)
    case simdgroupMma(dtype: AGX3Instruction.MatrixDtype)
    case simdReduce(op: AGX3Instruction.SimdReduceOp)
    case simdShuffle(mode: AGX3Instruction.SimdShuffleMode, lane: UInt8)
    case barrier(scope: AGX3Instruction.BarrierScope)
    case deviceMemory(isStore: Bool, words: UInt8)
    case rayTrace(subop: UInt8)
    case wait(mask: UInt8)
}

/// One decoded AGX3 machine-code instruction or an unrecognised 2-byte halfword.
public struct AGX3DecodedInstruction: Sendable, Equatable {
    public let offset: Int
    public let length: Int
    public let rawBytes: [UInt8]
    public let instruction: AGX3Instruction?
    public let mnemonic: String
    public let detail: AGX3OperandDetail?
}

/// Summary statistics over a disassembled AGX3 machine-code stream.
public struct AGX3DisassemblySummary: Sendable, Equatable {
    public let totalInstructions: Int
    public let unknownWords: Int
    public let barrierCount: Int
    public let simdOpCount: Int
    public let matrixOpCount: Int
    public let memoryOpCount: Int
    public let hasHardwareRaytracing: Bool
}

/// Whole-stream AGX3 (Apple G15+ / M3–M5) disassembler and operand inspector complementing
/// `AGX2Decoder` (M1/M2).
public enum AGX3Decoder: Sendable {
    /// Disassembles a raw AGX3 instruction byte stream from start to end, advancing by 2 bytes on
    /// unrecognised halfwords so every byte is accounted for without ever stalling.
    public static func disassemble(
        _ bytes: [UInt8],
        revision: AGXRevision = .agx3RevA
    ) -> [AGX3DecodedInstruction] {
        var result: [AGX3DecodedInstruction] = []
        var offset = 0
        while offset < bytes.count {
            if let (inst, len) = AGX3Instruction.decode(bytes, at: offset, revision: revision),
                len > 0, offset + len <= bytes.count
            {
                let slice = Array(bytes[offset ..< (offset + len)])
                result.append(
                    AGX3DecodedInstruction(
                        offset: offset,
                        length: len,
                        rawBytes: slice,
                        instruction: inst,
                        mnemonic: mnemonic(of: inst),
                        detail: operandDetail(of: inst)))
                offset += len
            } else {
                let step = Swift.min(2, bytes.count - offset)
                let slice = Array(bytes[offset ..< (offset + step)])
                result.append(
                    AGX3DecodedInstruction(
                        offset: offset,
                        length: step,
                        rawBytes: slice,
                        instruction: nil,
                        mnemonic: "unknown",
                        detail: nil))
                offset += step
            }
        }
        return result
    }

    /// Computes aggregate instruction-mix counters over a disassembled AGX3 stream.
    public static func summarize(_ decoded: [AGX3DecodedInstruction]) -> AGX3DisassemblySummary {
        var unknown = 0
        var barriers = 0
        var simd = 0
        var matrix = 0
        var memory = 0
        var hwRT = false
        for item in decoded {
            guard let inst = item.instruction else {
                unknown += 1
                continue
            }
            switch inst {
                case .barrier, .barrierCompact: barriers += 1
                case .simdReduce, .simdShuffle, .simdReduceRevC, .simdReduceRevD, .simdShuffleRevCD: simd += 1
                case .simdgroupMma, .simdgroupMmaRevCD: matrix += 1
                case .deviceLoad, .deviceStore: memory += 1
                case .rayTrace: hwRT = true
                default: break
            }
        }
        return AGX3DisassemblySummary(
            totalInstructions: decoded.count,
            unknownWords: unknown,
            barrierCount: barriers,
            simdOpCount: simd,
            matrixOpCount: matrix,
            memoryOpCount: memory,
            hasHardwareRaytracing: hwRT)
    }

    public static func mnemonic(of instruction: AGX3Instruction) -> String {
        switch instruction {
            case .binaryFloatReg(let op, _, _, _):
                op == .mul ? "fmul32" : "fadd32"
            case .binaryFloatImm(let op, _, _):
                op == .mul ? "fmul32.imm" : "fadd32.imm"
            case .fma32: "fma32"
            case .minMaxFloat(let op, _, _):
                op == .min ? "fmin32" : "fmax32"
            case .bitwise(let op, _, _):
                switch op {
                    case .xor: "ixor32"
                    case .and: "iand32"
                    case .or: "ior32"
                }
            case .simdgroupMma(let dtype, _):
                switch dtype {
                    case .halfToFloat: "hmma.f16_f32"
                    case .halfToHalf: "hmma.f16_f16"
                    case .floatToFloat: "hmma.f32_f32"
                }
            case .simdReduce(let op, _):
                switch op {
                    case .sum: "simd_sum"
                    case .product: "simd_product"
                    case .min: "simd_min"
                    case .max: "simd_max"
                }
            case .simdShuffle(let mode, _, _):
                switch mode {
                    case .simdXor: "simd_shuffle_xor"
                    case .quadXor: "quad_shuffle_xor"
                    case .broadcast: "simd_broadcast"
                }
            case .barrier(let scope), .barrierCompact(let scope):
                scope == .threadgroup ? "barrier.tg" : "barrier.dev"
            case .deviceLoad(let words, _), .deviceLoadRevC(let words, _), .deviceLoadRevD(let words, _):
                "ld.dev.w\(words)"
            case .deviceStore(let words, _), .deviceStoreRevC(let words, _), .deviceStoreRevD(let words, _):
                "st.dev.w\(words)"
            case .rayTrace: "ray_trace"
            case .wait, .memoryWaitRevC, .memoryWaitRevD: "wait"
            case .nopRevD: "nop"
            case .stop, .stopRevD: "stop"
            case .binaryFloatRevD(let op, _, _, let neg):
                op == .mul ? "fmul32.d" : (neg ? "fsub32.d" : "fadd32.d")
            case .binaryFloatImmRevD: "fadd32.imm.d"
            case .fma32RevD: "fma32.d"
            case .minMaxFloatRevD(let op): op == .min ? "fmin32.d" : "fmax32.d"
            case .bitwiseRevD(let op, _):
                switch op {
                    case .xor: "ixor32.d"
                    case .and: "iand32.d"
                    case .or: "ior32.d"
                }
            case .simdReduceRevC(let op, _), .simdReduceRevD(let op, _):
                switch op {
                    case .sum: "simd_sum"
                    case .product: "simd_product"
                    case .min: "simd_min"
                    case .max: "simd_max"
                }
            case .simdShuffleRevCD: "simd_shuffle_xor"
            case .simdgroupMmaRevCD: "hmma.f16_f32"
        }
    }

    public static func operandDetail(of instruction: AGX3Instruction) -> AGX3OperandDetail? {
        switch instruction {
            case .binaryFloatReg(let op, let a, let b, let neg),
                .binaryFloatRevD(let op, let a, let b, let neg):
                .binaryFloatReg(op: op, srcA: a, srcB: b, negateSrcB: neg)
            case .binaryFloatImm(_, let lit, _), .binaryFloatImmRevD(let lit, _):
                AGX3Instruction.floatLiteralValue(lit).map { .floatImmediate($0) }
            case .minMaxFloat(let op, let a, let b):
                .binaryFloatReg(op: op, srcA: a, srcB: b, negateSrcB: false)
            case .bitwise(let op, let a, let b):
                .bitwise(op: op, srcA: a, srcB: b)
            case .simdgroupMma(let dtype, _):
                .simdgroupMma(dtype: dtype)
            case .simdgroupMmaRevCD:
                .simdgroupMma(dtype: .halfToFloat)
            case .simdReduce(let op, _), .simdReduceRevC(let op, _), .simdReduceRevD(let op, _):
                .simdReduce(op: op)
            case .simdShuffle(let mode, _, let lane):
                .simdShuffle(mode: mode, lane: lane)
            case .barrier(let scope), .barrierCompact(let scope):
                .barrier(scope: scope)
            case .deviceLoad(let words, _), .deviceLoadRevC(let words, _), .deviceLoadRevD(let words, _):
                .deviceMemory(isStore: false, words: words)
            case .deviceStore(let words, _), .deviceStoreRevC(let words, _), .deviceStoreRevD(let words, _):
                .deviceMemory(isStore: true, words: words)
            case .rayTrace(let raw):
                .rayTrace(subop: raw.count > 2 ? raw[2] : 0)
            case .wait(let mask):
                .wait(mask: mask)
            case .fma32, .fma32RevD, .minMaxFloatRevD, .bitwiseRevD, .simdShuffleRevCD,
                .memoryWaitRevC, .memoryWaitRevD, .nopRevD, .stop, .stopRevD:
                nil
        }
    }
}
