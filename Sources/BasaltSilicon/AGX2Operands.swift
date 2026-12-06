/// Named Apple AGX2 (G13 / M1 & G14 / M2) special registers (`get_sr` operand `SR`),
/// sourced from Dougall Johnson's `applegpu` ISA documentation (BSD-3-Clause, commit `28dd8046`).
public enum AGX2SpecialRegister: UInt8, Sendable, Equatable, Hashable, CaseIterable {
    case threadgroupPositionInGridX = 0
    case threadgroupPositionInGridY = 1
    case threadgroupPositionInGridZ = 2
    case threadsPerThreadgroupX = 4
    case threadsPerThreadgroupY = 5
    case threadsPerThreadgroupZ = 6
    case dispatchThreadsPerThreadgroupX = 8
    case dispatchThreadsPerThreadgroupY = 9
    case dispatchThreadsPerThreadgroupZ = 10
    case coreIndex = 20
    case vmSlot = 21
    case threadPositionInThreadgroupX = 48
    case threadPositionInThreadgroupY = 49
    case threadPositionInThreadgroupZ = 50
    case threadIndexInThreadgroup = 51
    case threadIndexInSimdgroup = 52
    case simdgroupIndexInThreadgroup = 53
    case activeThreadIndexInQuadgroup = 56
    case activeThreadIndexInSimdgroup = 58
    case internalCoverageMask = 60
    case backfacing = 62
    case isActiveThread = 63
    case threadPositionInGridX = 80
    case threadPositionInGridY = 81
    case threadPositionInGridZ = 82
    case inputCoverageMask = 124
    case opfifoCmd = 144
    case opfifoDataLow = 146
    case opfifoDataHigh = 147

    /// Metal Shading Language attribute name corresponding to this special register.
    public var mslName: String {
        switch self {
            case .threadgroupPositionInGridX: "threadgroup_position_in_grid.x"
            case .threadgroupPositionInGridY: "threadgroup_position_in_grid.y"
            case .threadgroupPositionInGridZ: "threadgroup_position_in_grid.z"
            case .threadsPerThreadgroupX: "threads_per_threadgroup.x"
            case .threadsPerThreadgroupY: "threads_per_threadgroup.y"
            case .threadsPerThreadgroupZ: "threads_per_threadgroup.z"
            case .dispatchThreadsPerThreadgroupX: "dispatch_threads_per_threadgroup.x"
            case .dispatchThreadsPerThreadgroupY: "dispatch_threads_per_threadgroup.y"
            case .dispatchThreadsPerThreadgroupZ: "dispatch_threads_per_threadgroup.z"
            case .coreIndex: "core_index"
            case .vmSlot: "vm_slot"
            case .threadPositionInThreadgroupX: "thread_position_in_threadgroup.x"
            case .threadPositionInThreadgroupY: "thread_position_in_threadgroup.y"
            case .threadPositionInThreadgroupZ: "thread_position_in_threadgroup.z"
            case .threadIndexInThreadgroup: "thread_index_in_threadgroup"
            case .threadIndexInSimdgroup: "thread_index_in_simdgroup"
            case .simdgroupIndexInThreadgroup: "simdgroup_index_in_threadgroup"
            case .activeThreadIndexInQuadgroup: "active_thread_index_in_quadgroup"
            case .activeThreadIndexInSimdgroup: "active_thread_index_in_simdgroup"
            case .internalCoverageMask: "internal_coverage_mask"
            case .backfacing: "backfacing"
            case .isActiveThread: "is_active_thread"
            case .threadPositionInGridX: "thread_position_in_grid.x"
            case .threadPositionInGridY: "thread_position_in_grid.y"
            case .threadPositionInGridZ: "thread_position_in_grid.z"
            case .inputCoverageMask: "input_coverage_mask"
            case .opfifoCmd: "opfifo_cmd"
            case .opfifoDataLow: "opfifo_data_l"
            case .opfifoDataHigh: "opfifo_data_h"
        }
    }
}

/// Element format carried by AGX2 `device_load` / `device_store` instructions (`applegpu.py`).
public enum AGX2MemoryFormat: UInt8, Sendable, Equatable, Hashable {
    case i8 = 0
    case i16 = 1
    case i32 = 2
    case f16 = 3
    case u8Norm = 4
    case s8Norm = 5
    case u16Norm = 6
    case s16Norm = 7
    case rgb10a2 = 8
    case rg11b10f = 10
    case rgb9e5 = 11

    /// Byte width of one scalar element in this format.
    public var scalarByteWidth: Int {
        switch self {
            case .i8, .u8Norm, .s8Norm: 1
            case .i16, .f16, .u16Norm, .s16Norm: 2
            case .i32, .rgb10a2, .rg11b10f, .rgb9e5: 4
        }
    }
}

/// AGX2 8-bit floating-point immediate codec (1 sign bit, 3 exponent bits, 4 mantissa bits, bias 7).
/// Matches `decode_float_immediate` in `dougallj/applegpu` (`applegpu.py`).
public enum AGX2FloatImmediate {
    /// Decodes an AGX2 8-bit float immediate into IEEE-754 `Float`.
    public static func decode(_ raw: UInt8) -> Float {
        let sign: Float = (raw & 0x80) != 0 ? -1.0 : 1.0
        let exponent = Int((raw & 0x70) >> 4)
        let mantissa = Int(raw & 0x0f)
        if exponent == 0 {
            return sign * Float(mantissa) / 64.0
        }
        let scale = Float(1 << max(0, exponent - 7)) / Float(1 << max(0, 7 - exponent))
        return sign * Float(0x10 | mantissa) * scale
    }

    /// Encodes an exact representable `Float` into its AGX2 8-bit float immediate, or `nil`.
    public static func encode(_ value: Float) -> UInt8? {
        for candidate in UInt8.min ... UInt8.max where decode(candidate) == value {
            return candidate
        }
        return nil
    }
}

/// Decoded operand-level summary extracted from an AGX2 (M1 / M2) instruction word.
public enum AGX2OperandDetail: Sendable, Equatable {
    /// `get_sr rD, srN` — reads a hardware special register (`SR = bits[21:16] | (bits[27:26] << 6)`).
    case getSpecialRegister(rawIndex: UInt8, known: AGX2SpecialRegister?)
    /// `device_load` / `device_store` — wait group `g` (bit 30), format `F` (bits[9:7] | bit 48 << 3),
    /// 4-lane vector mask (bits[55:52] on 8-byte long form), and unsigned index flag (bit 25).
    case deviceMemory(
        isStore: Bool, waitGroup: UInt8, format: AGX2MemoryFormat?, rawFormat: UInt8,
        vectorMask: UInt8, unsignedIndex: Bool)
    /// `wait i` — scoreboard wait on load group `i` (bit 8).
    case scoreboardWait(group: UInt8)
    /// `simd_matrix_fmadd32` / `simd_matrix_fmadd16` — 8×8 simdgroup matrix multiply-accumulate.
    case simdMatrixMultiply(isFP32Accumulator: Bool)
    /// `threadgroup_barrier` (`0x68`).
    case threadgroupBarrier
    /// `stop` (`0x0088`) or `trap` (`0x0008`).
    case terminator(isTrap: Bool)
}

extension AGX2Decoder {
    /// Extracts operand-level hardware detail (special registers, scoreboard wait groups, memory
    /// formats/masks, and HMMA precision) from a decoded AGX2 instruction word (`dougallj/applegpu`).
    public static func operandDetail(
        mnemonic: String, word: UInt128, length: Int
    ) -> AGX2OperandDetail? {
        switch mnemonic {
            case "get_sr":
                let low6 = UInt8((word >> 16) & 0x3f)
                let high2 = UInt8((word >> 26) & 0x03)
                let index = low6 | (high2 << 6)
                return .getSpecialRegister(
                    rawIndex: index, known: AGX2SpecialRegister(rawValue: index))
            case "device_load", "device_store":
                let isStore = mnemonic == "device_store"
                let waitGroup = UInt8((word >> 30) & 0x1)
                let fmtLow = UInt8((word >> 7) & 0x7)
                let fmtHigh = length >= 8 ? UInt8((word >> 48) & 0x1) : 0
                let rawFmt = fmtLow | (fmtHigh << 3)
                let mask = length >= 8 ? UInt8((word >> 52) & 0xf) : 0x1
                let unsignedIdx = ((word >> 25) & 0x1) == 1
                return .deviceMemory(
                    isStore: isStore,
                    waitGroup: waitGroup,
                    format: AGX2MemoryFormat(rawValue: rawFmt),
                    rawFormat: rawFmt,
                    vectorMask: mask,
                    unsignedIndex: unsignedIdx)
            case "wait":
                return .scoreboardWait(group: UInt8((word >> 8) & 0x1))
            case "simd_matrix_fmadd32":
                return .simdMatrixMultiply(isFP32Accumulator: true)
            case "simd_matrix_fmadd16":
                return .simdMatrixMultiply(isFP32Accumulator: false)
            case "threadgroup_barrier":
                return .threadgroupBarrier
            case "stop":
                return .terminator(isTrap: false)
            case "trap":
                return .terminator(isTrap: true)
            default:
                return nil
        }
    }
}
