/// Apple GPU instruction-set generation declared by the low nibble of a Mach-O GPU `cpusubtype`.
public enum AGXISA: Sendable, Equatable, Hashable {
    /// Apple G13 & G14 (M1 and M2 families; byte-identical ISA across M1 and M2 Pro).
    case agx2
    /// Apple G15+ (M3, M4, M5 families; independent variable-length ISA with hardware RT `0x5f`).
    case agx3
    /// Unrecognised generation nibble.
    case unknown(UInt8)

    /// Infers the ISA generation from a GPU Mach-O `cpusubtype`.
    public init(cpuSubtype: UInt32) {
        switch cpuSubtype & 0x0f {
            case 2: self = .agx2
            case 3: self = .agx3
            case let other: self = .unknown(UInt8(other))
        }
    }
}

/// Named Apple GPU architecture from `MTLBinaryArchive` / `metal-tt` Mach-O headers.
public struct AGXArchitecture: Sendable, Equatable, Hashable {
    /// Toolchain architecture identifier (e.g. `"applegpu_g14s"`, `"applegpu_g15g"`).
    public let name: String
    /// Mach-O `cpusubtype`.
    public let subtype: UInt32
    /// Instruction-set generation (`agx2` or `agx3`).
    public var isa: AGXISA { AGXISA(cpuSubtype: subtype) }

    public init(name: String, subtype: UInt32) {
        self.name = name
        self.subtype = subtype
    }

    /// Every observed Apple GPU Mach-O subtype (`docs/domain/agx/0002`).
    // @dl:accept -- static table of observed Apple GPU Mach-O subtypes
    public static let known: [AGXArchitecture] = [
        // @dl:accept -- static table of observed Apple GPU Mach-O subtypes
        AGXArchitecture(name: "applegpu_g13d", subtype: 0x252),
        AGXArchitecture(name: "applegpu_g13g", subtype: 0x142),
        AGXArchitecture(name: "applegpu_g13s", subtype: 0x212),
        AGXArchitecture(name: "applegpu_g14d", subtype: 0x1f2),
        AGXArchitecture(name: "applegpu_g14g", subtype: 0x192),
        AGXArchitecture(name: "applegpu_g14s", subtype: 0x1b2),
        AGXArchitecture(name: "applegpu_g15d", subtype: 0x0b3),
        AGXArchitecture(name: "applegpu_g15g", subtype: 0x113),
        AGXArchitecture(name: "applegpu_g15s", subtype: 0x1a3),
        AGXArchitecture(name: "applegpu_g16g", subtype: 0x193),
        AGXArchitecture(name: "applegpu_g16s", subtype: 0x1d3),
        AGXArchitecture(name: "applegpu_g17d", subtype: 0x183),
        AGXArchitecture(name: "applegpu_g17g", subtype: 0x153),
        AGXArchitecture(name: "applegpu_g17p", subtype: 0x143),
        AGXArchitecture(name: "applegpu_g17s", subtype: 0x163),
        AGXArchitecture(name: "applegpu_g18g", subtype: 0x1c3),
        AGXArchitecture(name: "applegpu_g18m", subtype: 0x1f3),
        AGXArchitecture(name: "applegpu_g19p", subtype: 0x1e3)
    ]

    /// Looks up a known GPU architecture by Mach-O `cpusubtype`.
    public static func named(subtype: UInt32) -> AGXArchitecture? {
        known.first { $0.subtype == subtype }
    }
}

/// Hardware-verified AGX3 (Apple G15+ / M3+) instruction decoder & encoder
/// (`docs/domain/agx/0007`, `0016`, `0017`, `0018`).
public enum AGX3Instruction: Sendable, Equatable {
    public enum FloatOp: Sendable, Equatable {
        case add
        case mul
        case max
        case min
    }

    public enum BitwiseOp: Sendable, Equatable {
        case xor
        case and
        case or
    }

    public enum MatrixDtype: Sendable, Equatable {
        case halfToFloat
        case halfToHalf
        case floatToFloat
    }

    public enum SimdReduceOp: Sendable, Equatable {
        case sum
        case product
        case min
        case max
    }

    public enum SimdShuffleMode: Sendable, Equatable {
        case simdXor
        case quadXor
        case broadcast
    }

    public enum BarrierScope: Sendable, Equatable {
        case threadgroup
        case device
    }

    /// 6-byte register-register `fadd32` / `fmul32` (`0x09`).
    case binaryFloatReg(op: FloatOp, srcA: UInt8, srcB: UInt8, negateSrcB: Bool)
    /// 6-byte register-immediate `fadd32` / `fmul32` (`0x09`, 6-bit float literal).
    case binaryFloatImm(op: FloatOp, literal: UInt8, src: UInt8)
    /// 8-byte `fma32` (`0x09`, `b2 = 0x1e`, `b7 = 0xc0`).
    case fma32(payload: [UInt8])
    /// 6-byte `fmax32` / `fmin32` (`0x12`, `b2 = 0x1e`).
    case minMaxFloat(op: FloatOp, srcA: UInt8, srcB: UInt8)
    /// 10-byte 32-bit bitwise `xor` / `and` / `or` (`0x0b`).
    case bitwise(op: BitwiseOp, srcA: UInt8, srcB: UInt8)
    /// 12-byte 8×8 hardware matrix multiply-accumulate (`0xcf`).
    case simdgroupMma(dtype: MatrixDtype, raw: [UInt8])
    /// 8-byte SIMD reduction (`simd_sum` / `simd_product` / `simd_min` / `simd_max`).
    case simdReduce(op: SimdReduceOp, routing: [UInt8])
    /// 10-byte SIMD/quad lane shuffle or broadcast (`lane` in `0...31`).
    case simdShuffle(mode: SimdShuffleMode, routing: [UInt8], lane: UInt8)
    /// 6-byte execution/memory barrier (`0x07 0x04 0x54 ...`).
    case barrier(scope: BarrierScope)
    /// 14-byte device memory load (`0x67`, `words ∈ {1, 2, 4}`).
    case deviceLoad(words: UInt8, raw: [UInt8])
    /// 14-byte device memory store (`0xe7`, `words ∈ {1, 2, 4}`).
    case deviceStore(words: UInt8, raw: [UInt8])
    /// 14-byte hardware raytracing unit call (`0x5f 0x02 ...`, G15+ only).
    case rayTrace(raw: [UInt8])
    /// 2-byte scoreboard wait (`0x06 <mask>`; `0x00` = nop, `0x80` = wait memory).
    case wait(mask: UInt8)
    /// 2-byte shader stop (`0x0e 0x00`).
    case stop

    /// Decodes an AGX3 6-bit unsigned float literal (`byte & 0x81 == 0x81`).
    public static func floatLiteralValue(_ byte: UInt8) -> Float? {
        guard (byte & 0x81) == 0x81 else { return nil }
        let exp = UInt32((byte >> 4) & 0x7)
        let mant = Float((byte >> 1) & 0x7)
        if exp == 0 {
            return mant / 32.0
        }
        let scale = Float(bitPattern: (124 + exp) << 23)
        return (1.0 + mant / 8.0) * scale
    }

    /// Exact inverse of `floatLiteralValue(_:)`; returns `nil` if `value` is not one of the 64 literals.
    public static func encodeFloatLiteral(_ value: Float) -> UInt8? {
        guard value.isFinite, value.sign == .plus else { return nil }
        for idx: UInt8 in 0 ..< 64 {
            let byte = 0x81 | (idx << 1)
            if floatLiteralValue(byte)?.bitPattern == value.bitPattern {
                return byte
            }
        }
        return nil
    }

    /// Decodes one recognised AGX3 instruction at `offset` inside `bytes`, returning `(inst, length)`.
    public static func decode(_ bytes: [UInt8], at offset: Int) -> (AGX3Instruction, Int)? {
        decodeControlAndSimd(bytes, at: offset)
            ?? decodeMemoryAndMatrix(bytes, at: offset)
            ?? decodeALU(bytes, at: offset)
    }

    /// Encodes this AGX3 instruction back to exact hardware machine-code bytes.
    // @dl:accept -- exhaustive per-opcode AGX3 hardware byte encoder; parallel switch arms reflect orthogonal ISA classes
    public func encode() -> [UInt8] {
        switch self {
            case .binaryFloatReg(let op, let a, let b, let neg):
                let opByte: UInt8 = (op == .mul) ? 0x1d : 0x1c
                return [0x09, a, opByte, b, 0x00, neg ? 0xc8 : 0xc0]
            case .binaryFloatImm(let op, let lit, let src):
                let opByte: UInt8 = (op == .mul) ? 0x15 : 0x14
                return [0x09, lit, opByte, src, 0x80, 0xc0]
            case .fma32(let payload):
                return [0x09] + payload + [0xc0]
            case .minMaxFloat(let op, let a, let b):
                return [0x12, a, 0x1e, b, op == .min ? 0x01 : 0x00, 0xc0]
            // @dl:accept -- orthogonal AGX3 instruction encoders return exact fixed-width byte layouts
            case .bitwise(let op, let a, let b):
                let (opByte, s4, s5): (UInt8, UInt8, UInt8) =
                    switch op {
                        case .xor: (0x1e, 0x02, 0x08)
                        case .and: (0x1f, 0x00, 0x00)
                        case .or: (0x1f, 0x02, 0x08)
                    }
                return [0x0b, a, opByte, b, s4, s5, 0x00, 0x80, 0x00, 0x00]
            case .simdgroupMma(_, let raw), .deviceLoad(_, let raw), .deviceStore(_, let raw),
                .rayTrace(let raw):
                return raw
            case .simdReduce(let op, let r):
                let (b0, b1, b6): (UInt8, UInt8, UInt8) =
                    switch op {
                        case .sum: (0x3f, 0x06, 0x14)
                        case .product: (0xbf, 0x06, 0x14)
                        case .min: (0xbf, 0x05, 0x08)
                        case .max: (0xbf, 0x07, 0x08)
                    }
                return [b0, b1, r[0], r[1], r[2], r[3], b6, 0x12]
            case .simdShuffle(let mode, let r, let lane):
                let (b0, b1): (UInt8, UInt8) =
                    switch mode {
                        case .simdXor: (0xc7, 0x04)
                        case .quadXor: (0xc7, 0x00)
                        case .broadcast: (0x47, 0x04)
                    }
                return [b0, b1, r[0], r[1], r[2], r[3], lane << 1, 0x2c, 0x04, 0x00]
            case .barrier(let scope):
                switch scope {
                    case .threadgroup: return [0x07, 0x04, 0x54, 0x61, 0x09, 0x00]
                    case .device: return [0x07, 0x04, 0x54, 0x85, 0x08, 0x00]
                }
            case .wait(let mask):
                return [0x06, mask]
            case .stop:
                return [0x0e, 0x00]
        }
    }

    // @dl:accept -- orthogonal AGX3 opcode decoders share compact fixed-offset byte-slice checks
    private static func decodeControlAndSimd(
        _ b: [UInt8], at i: Int
    ) -> (AGX3Instruction, Int)? {
        let rem = b.count - i
        guard rem >= 2 else { return nil }
        if b[i] == 0x0e, b[i + 1] == 0x00 { return (.stop, 2) }
        if b[i] == 0x06 { return (.wait(mask: b[i + 1]), 2) }
        if rem >= 6, b[i] == 0x07, b[i + 1] == 0x04, b[i + 2] == 0x54, b[i + 5] == 0x00 {
            if b[i + 3] == 0x61, b[i + 4] == 0x09 { return (.barrier(scope: .threadgroup), 6) }
            if b[i + 3] == 0x85, b[i + 4] == 0x08 { return (.barrier(scope: .device), 6) }
        }
        if rem >= 8, b[i + 7] == 0x12 {
            let op: SimdReduceOp? =
                // @dl:accept -- orthogonal AGX3 opcode switch decoders inspect distinct fixed byte positions
                switch (b[i], b[i + 1], b[i + 6]) {
                    case (0x3f, 0x06, 0x14): .sum
                    // @dl:accept -- orthogonal AGX3 opcode switch decoders inspect distinct fixed byte positions
                    case (0xbf, 0x06, 0x14): .product
                    case (0xbf, 0x05, 0x08): .min
                    case (0xbf, 0x07, 0x08): .max
                    default: nil
                }
            if let op {
                return (.simdReduce(op: op, routing: Array(b[(i + 2) ..< (i + 6)])), 8)
            }
        }
        if rem >= 10, b[i + 7] == 0x2c, b[i + 8] == 0x04, b[i + 9] == 0x00, (b[i + 6] & 1) == 0 {
            let mode: SimdShuffleMode? =
                switch (b[i], b[i + 1]) {
                    case (0xc7, 0x04): .simdXor
                    case (0xc7, 0x00): .quadXor
                    case (0x47, 0x04): .broadcast
                    default: nil
                }
            if let mode {
                return (
                    .simdShuffle(
                        // @dl:accept -- orthogonal AGX3 opcode switch decoders inspect distinct fixed byte positions
                        mode: mode, routing: Array(b[(i + 2) ..< (i + 6)]), lane: b[i + 6] >> 1),
                    10
                )
            }
        }
        return nil
    }

    // @dl:accept -- orthogonal AGX3 opcode decoders share compact fixed-offset byte-slice checks
    private static func decodeMemoryAndMatrix(
        _ b: [UInt8], at i: Int
    ) -> (AGX3Instruction, Int)? {
        let rem = b.count - i
        if rem >= 14, b[i] == 0x67, b[i + 6] == 0x20,
            b[i + 5] == 1 || b[i + 5] == 2 || b[i + 5] == 4
        {
            return (.deviceLoad(words: b[i + 5], raw: Array(b[i ..< (i + 14)])), 14)
        }
        if rem >= 14, b[i] == 0xe7, b[i + 6] == 0x21,
            b[i + 5] == 1 || b[i + 5] == 2 || b[i + 5] == 4
        {
            return (.deviceStore(words: b[i + 5], raw: Array(b[i ..< (i + 14)])), 14)
        }
        if rem >= 14, b[i] == 0x5f, b[i + 1] == 0x02,
            b[i + 2] == 0x04 || b[i + 2] == 0x54 || b[i + 2] == 0x56
        {
            return (.rayTrace(raw: Array(b[i ..< (i + 14)])), 14)
        }
        if rem >= 12, b[i] == 0xcf, (b[i + 2] & 0xfc) == 0x54 {
            let dtype: MatrixDtype? =
                // @dl:accept -- orthogonal AGX3 opcode switch decoders inspect distinct fixed byte positions
                switch (b[i + 1], b[i + 5] & 0x0c, b[i + 11]) {
                    case (0x02, 0x08, 0x01): .halfToFloat
                    case (0x00, 0x08, 0x00): .halfToHalf
                    case (0x02, 0x04, 0x01): .floatToFloat
                    default: nil
                }
            if let dtype {
                return (.simdgroupMma(dtype: dtype, raw: Array(b[i ..< (i + 12)])), 12)
            }
        }
        return nil
    }

    // @dl:accept -- orthogonal AGX3 opcode decoders share compact fixed-offset byte-slice checks
    private static func decodeALU(_ b: [UInt8], at i: Int) -> (AGX3Instruction, Int)? {
        let rem = b.count - i
        if rem >= 8, b[i] == 0x09, b[i + 2] == 0x1e, b[i + 7] == 0xc0 {
            return (.fma32(payload: Array(b[(i + 1) ..< (i + 7)])), 8)
        }
        if rem >= 6, b[i] == 0x09 {
            let b2 = b[i + 2]
            let b4 = b[i + 4]
            let b5 = b[i + 5]
            if b2 == 0x1c || b2 == 0x1d, b4 == 0x00, (b5 & 0xf7) == 0xc0 {
                return (
                    .binaryFloatReg(
                        op: b2 == 0x1d ? .mul : .add,
                        srcA: b[i + 1], srcB: b[i + 3], negateSrcB: (b5 & 0x08) != 0),
                    6
                )
            }
            if b2 == 0x14 || b2 == 0x15, b4 == 0x80, b5 == 0xc0,
                floatLiteralValue(b[i + 1]) != nil
            {
                return (
                    .binaryFloatImm(
                        op: b2 == 0x15 ? .mul : .add, literal: b[i + 1], src: b[i + 3]),
                    6
                )
            }
        }
        if rem >= 6, b[i] == 0x12, b[i + 2] == 0x1e, b[i + 5] == 0xc0,
            b[i + 4] == 0x00 || b[i + 4] == 0x01
        {
            return (
                .minMaxFloat(op: b[i + 4] == 0x01 ? .min : .max, srcA: b[i + 1], srcB: b[i + 3]),
                6
            )
        }
        if rem >= 10, b[i] == 0x0b, b[i + 6] == 0x00, b[i + 7] == 0x80 {
            let op: BitwiseOp? =
                switch (b[i + 2], b[i + 4], b[i + 5]) {
                    case (0x1e, 0x02, 0x08): .xor
                    case (0x1f, 0x00, 0x00): .and
                    case (0x1f, 0x02, 0x08): .or
                    default: nil
                }
            if let op {
                return (.bitwise(op: op, srcA: b[i + 1], srcB: b[i + 3]), 10)
            }
        }
        return nil
    }
}
