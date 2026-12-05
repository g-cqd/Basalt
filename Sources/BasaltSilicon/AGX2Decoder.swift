/// One decoded AGX2 (Apple G13/G14: M1 & M2 family) machine-code item, mirroring
/// `Native/crates/agx/src/isa/agx2.rs` (reference `dougallj/applegpu` structural table).
public enum AGX2Item: Sendable, Equatable {
    /// Recognised AGX2 instruction with byte offset, length, mnemonic, and masked word.
    case instruction(offset: Int, length: Int, mnemonic: String, word: UInt128)
    /// Zero-halfword alignment padding run between shader functions.
    case padding(offset: Int, length: Int)
    /// Unrecognised 2-byte halfword stepped over.
    case unknown(offset: Int)
}

/// Summary of instruction-mix density extracted from an AGX2 (`g13`/`g14`, M1/M2) `__TEXT,__text` slice.
// @dl:accept -- distinct public audit value type mirroring AGX3Audit's Mach-O metadata fields for AGX2
public struct AGX2Audit: Sendable, Equatable {
    public let subtype: UInt32
    public let architectureName: String?
    public let textByteCount: Int
    public let instructionCount: Int
    public let unknownHalfwordCount: Int
    public let fmaCount: Int
    public let memoryOpCount: Int
    public let barrierCount: Int
    public let controlFlowCount: Int
    public let simdCount: Int
    public let stopCount: Int
}

/// Complete AGX2 (Apple G13/G14: M1 & M2 family) decoder and auditor backed by the 161-descriptor
/// structural table from `AGX2Table`.
public enum AGX2Decoder {
    private static let maxLength = 12

    /// Reads up to 12 little-endian bytes at `offset` (zero-extended past buffer end).
    public static func word(in code: [UInt8], at offset: Int) -> UInt128 {
        var value: UInt128 = 0
        let count = min(maxLength, code.count - offset)
        guard count > 0 else { return 0 }
        for idx in 0 ..< count {
            value |= UInt128(code[offset + idx]) << UInt128(idx * 8)
        }
        return value
    }

    /// Recognises the first matching AGX2 descriptor for `word`, returning `(descriptor, byteLength)`.
    public static func recognise(_ word: UInt128) -> (AGX2Descriptor, Int)? {
        for desc in AGX2Table.descriptors {
            let isLong = ((word >> UInt128(desc.lengthBit)) & 1) == 1
            let byteLen = Int(isLong ? desc.longSize : desc.shortSize)
            let masked = word & lowBits(byteWidth: byteLen)
            if (masked & desc.mask) == desc.bits {
                return (desc, byteLen)
            }
        }
        return nil
    }

    /// Disassembles an AGX2 `__TEXT,__text` buffer from start to end.
    public static func decode(_ code: [UInt8]) -> [AGX2Item] {
        var items: [AGX2Item] = []
        var offset = 0
        while offset < code.count {
            let w = word(in: code, at: offset)
            if w.trailingZeroBitCount >= 32 {
                let start = offset
                while offset < code.count, word(in: code, at: offset).trailingZeroBitCount >= 16 {
                    offset += 2
                }
                items.append(.padding(offset: start, length: offset - start))
                continue
            }
            if let (desc, len) = recognise(w) {
                items.append(
                    .instruction(
                        offset: offset,
                        length: len,
                        mnemonic: desc.mnemonic,
                        word: w & lowBits(byteWidth: len)))
                offset += max(len, 2)
            } else {
                items.append(.unknown(offset: offset))
                offset += 2
            }
        }
        return items
    }

    /// Audits an AGX2 slice for ALU FMA, device/local memory, barrier, control-flow, and SIMD counts.
    public static func audit(_ code: [UInt8], subtype: UInt32) -> AGX2Audit {
        var instCount = 0
        var unknownCount = 0
        var fma = 0
        var mem = 0
        var barriers = 0
        var cf = 0
        var simd = 0
        var stops = 0
        for item in decode(code) {
            switch item {
                case .instruction(_, _, let m, _):
                    instCount += 1
                    if m.hasPrefix("fmadd") || m.hasPrefix("fadd") || m.hasPrefix("fmul") {
                        fma += 1
                    } else if m.contains("load") || m.contains("store") || m.hasPrefix("atomic") {
                        mem += 1
                    } else if m.contains("barrier") || m == "memory_barrier" {
                        barriers += 1
                    } else if m.hasPrefix("if_") || m.hasPrefix("else_") || m.hasPrefix("while_")
                        || m.hasPrefix("jmp") || m == "pop_exec"
                    {
                        cf += 1
                    } else if m.hasPrefix("simd") || m.hasPrefix("quad") {
                        simd += 1
                    } else if m == "stop" {
                        stops += 1
                    }
                case .unknown:
                    unknownCount += 1
                case .padding:
                    break
            }
        }
        return AGX2Audit(
            subtype: subtype,
            architectureName: AGXArchitecture.named(subtype: subtype)?.name,
            textByteCount: code.count,
            instructionCount: instCount,
            unknownHalfwordCount: unknownCount,
            fmaCount: fma,
            memoryOpCount: mem,
            barrierCount: barriers,
            controlFlowCount: cf,
            simdCount: simd,
            stopCount: stops
        )
    }

    private static func lowBits(byteWidth: Int) -> UInt128 {
        let bits = byteWidth * 8
        if bits >= 128 { return UInt128.max }
        return (UInt128(1) << UInt128(bits)) - 1
    }
}
