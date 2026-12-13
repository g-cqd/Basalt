/// Apple GPU instruction-set generation declared by the low nibble of a Mach-O GPU `cpusubtype`.
public enum AGXISA: Sendable, Equatable, Hashable {
    /// Apple G12–G14 & G15 phone (A13–A16, M1 and M2 families; byte-identical ISA across A14–A16 and M1–M2).
    case agx2
    /// Apple G15+ (M3–M6, A17 Pro–A20; variable-length ISA with Dynamic Caching & hardware RT `0x5f`).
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

/// Empirically verified Apple Silicon GPU machine-code equivalence classes across macOS and iOS
/// (`docs/domain/agx/0020`). Parts within the same revision emit bit-for-bit identical `__TEXT,__text`.
public enum AGXRevision: String, Sendable, Equatable, Hashable {
    /// A13 (`g12p`): AGX2 without hardware `simd_sum` (software reduction expansion).
    case agx2Legacy = "agx2-legacy"
    /// A14–A16 (`g13p`/`g14p`/`g15p`) & M1–M2 (`g13g/s/d`, `g14g/s/d`): unified AGX2 ISA.
    case agx2Unified = "agx2-unified"
    /// Base M3 (`g15g`): AGX3 with explicit `06 04`/`06 80` + `06 00`×3 scoreboard waits.
    case agx3RevA = "agx3-revA"
    /// M3 Pro/Max (`g15s/d`), M4 (`g16g/s`), A17 Pro (`g16p`), A18 (`g17p`): AGX3 without scoreboard sleds.
    case agx3RevB = "agx3-revB"
    /// M5 (`g17g/s/d`), A19 Pro (`g18p`): Apple10 compact 8B `0f`/`2f` ld/st, `27 51` barrier, Neural Accelerators.
    case agx3RevC = "agx3-revC"
    /// M6 (`g18g`, `g18m`), A20 (`g19p`): Apple11 fixed-8B `e5`/`ed`/`a5`/`f5` FP32 ALU, `08 00` nop, `08 04` stop.
    case agx3RevD = "agx3-revD"
    /// Unclassified subtype.
    case unknown

    public static func classify(subtype: UInt32) -> Self {
        if let arch = AGXArchitecture.named(subtype: subtype) { return arch.revision }
        switch subtype & 0x0f {
            case 2: return .agx2Unified
            case 3: return .agx3RevB
            default: return .unknown
        }
    }
}

/// Named Apple GPU architecture from `MTLBinaryArchive` / `metal-tt` Mach-O headers.
public struct AGXArchitecture: Sendable, Equatable, Hashable {
    /// Toolchain architecture identifier (e.g. `"applegpu_g14s"`, `"applegpu_g15g"`, `"applegpu_g18g"`).
    public let name: String
    /// Mach-O `cpusubtype`.
    public let subtype: UInt32
    /// Machine-code equivalence class (`docs/domain/agx/0020`).
    public let revision: AGXRevision
    /// Whether this part is iOS/phone-only in `metal-tt`.
    public let isPhoneOnly: Bool
    /// Instruction-set generation (`agx2` or `agx3`).
    public var isa: AGXISA { AGXISA(cpuSubtype: subtype) }

    public init(
        name: String,
        subtype: UInt32,
        revision: AGXRevision? = nil,
        isPhoneOnly: Bool = false
    ) {
        self.name = name
        self.subtype = subtype
        self.revision = revision ?? ((subtype & 0x0f) == 2 ? .agx2Unified : .agx3RevB)
        self.isPhoneOnly = isPhoneOnly
    }

    /// Every observed Apple GPU Mach-O subtype across macOS & iOS (`docs/domain/agx/0002`, `0020`).
    // @dl:accept -- static table of observed Apple GPU Mach-O subtypes
    public static let known: [AGXArchitecture] = [
        AGXArchitecture(name: "applegpu_g12p", subtype: 0x0d2, revision: .agx2Legacy, isPhoneOnly: true),
        AGXArchitecture(name: "applegpu_g13p", subtype: 0x122, revision: .agx2Unified, isPhoneOnly: true),
        AGXArchitecture(name: "applegpu_g13g", subtype: 0x142, revision: .agx2Unified),
        AGXArchitecture(name: "applegpu_g13s", subtype: 0x212, revision: .agx2Unified),
        AGXArchitecture(name: "applegpu_g13d", subtype: 0x252, revision: .agx2Unified),
        AGXArchitecture(name: "applegpu_g14p", subtype: 0x172, revision: .agx2Unified, isPhoneOnly: true),
        AGXArchitecture(name: "applegpu_g14g", subtype: 0x192, revision: .agx2Unified),
        AGXArchitecture(name: "applegpu_g14s", subtype: 0x1b2, revision: .agx2Unified),
        AGXArchitecture(name: "applegpu_g14d", subtype: 0x1f2, revision: .agx2Unified),
        AGXArchitecture(name: "applegpu_g15p", subtype: 0x262, revision: .agx2Unified, isPhoneOnly: true),
        AGXArchitecture(name: "applegpu_g15g", subtype: 0x113, revision: .agx3RevA),
        AGXArchitecture(name: "applegpu_g15s", subtype: 0x1a3, revision: .agx3RevB),
        AGXArchitecture(name: "applegpu_g15d", subtype: 0x0b3, revision: .agx3RevB),
        AGXArchitecture(name: "applegpu_g16p", subtype: 0x1b3, revision: .agx3RevB, isPhoneOnly: true),
        AGXArchitecture(name: "applegpu_g16g", subtype: 0x193, revision: .agx3RevB),
        AGXArchitecture(name: "applegpu_g16s", subtype: 0x1d3, revision: .agx3RevB),
        AGXArchitecture(name: "applegpu_g17p", subtype: 0x143, revision: .agx3RevB),
        AGXArchitecture(name: "applegpu_g17g", subtype: 0x153, revision: .agx3RevC),
        AGXArchitecture(name: "applegpu_g17s", subtype: 0x163, revision: .agx3RevC),
        AGXArchitecture(name: "applegpu_g17d", subtype: 0x183, revision: .agx3RevC),
        AGXArchitecture(name: "applegpu_g18p", subtype: 0x173, revision: .agx3RevC, isPhoneOnly: true),
        AGXArchitecture(name: "applegpu_g18g", subtype: 0x1c3, revision: .agx3RevD),
        AGXArchitecture(name: "applegpu_g18m", subtype: 0x1f3, revision: .agx3RevD),
        AGXArchitecture(name: "applegpu_g19p", subtype: 0x1e3, revision: .agx3RevD, isPhoneOnly: true)
    ]

    /// Looks up a known GPU architecture by Mach-O `cpusubtype`.
    public static func named(subtype: UInt32) -> AGXArchitecture? {
        known.first { $0.subtype == subtype }
    }

    /// Looks up a known GPU architecture by toolchain name (e.g. `"applegpu_g18g"`).
    public static func named(_ name: String) -> AGXArchitecture? {
        known.first { $0.name == name }
    }
}

/// Hardware-verified AGX3 (Apple G15–G19 / M3–M6, A17 Pro–A20) instruction decoder & encoder
/// (`docs/domain/agx/0007`, `0016`, `0017`, `0018`, `0020`).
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

    // RevA / RevB (M3, M4, A17 Pro, A18) encodings
    case binaryFloatReg(op: FloatOp, srcA: UInt8, srcB: UInt8, negateSrcB: Bool)
    case binaryFloatImm(op: FloatOp, literal: UInt8, src: UInt8)
    case fma32(payload: [UInt8])
    case minMaxFloat(op: FloatOp, srcA: UInt8, srcB: UInt8)
    case bitwise(op: BitwiseOp, srcA: UInt8, srcB: UInt8)
    case simdgroupMma(dtype: MatrixDtype, raw: [UInt8])
    case simdReduce(op: SimdReduceOp, routing: [UInt8])
    case simdShuffle(mode: SimdShuffleMode, routing: [UInt8], lane: UInt8)
    case barrier(scope: BarrierScope)
    case deviceLoad(words: UInt8, raw: [UInt8])
    case deviceStore(words: UInt8, raw: [UInt8])
    case rayTrace(raw: [UInt8])
    case wait(mask: UInt8)
    case stop

    // RevC (M5, A19 Pro) & RevD (M6, A20) encodings (`docs/domain/agx/0020`)
    case barrierCompact(scope: BarrierScope)
    case simdReduceRevC(op: SimdReduceOp, raw: [UInt8])
    case simdReduceRevD(op: SimdReduceOp, routing: [UInt8])
    case simdShuffleRevCD(raw: [UInt8])
    case simdgroupMmaRevCD(raw: [UInt8])
    case binaryFloatRevD(op: FloatOp, srcA: UInt8, srcB: UInt8, negateSrcB: Bool)
    case binaryFloatImmRevD(literal: UInt8, src: UInt8)
    case fma32RevD(srcA: UInt8, srcB: UInt8, tail: [UInt8])
    case minMaxFloatRevD(op: FloatOp)
    case bitwiseRevD(op: BitwiseOp, raw: [UInt8])
    case deviceLoadRevC(words: UInt8, raw: [UInt8])
    case deviceStoreRevC(words: UInt8, raw: [UInt8])
    case deviceLoadRevD(words: UInt8, raw: [UInt8])
    case deviceStoreRevD(words: UInt8, raw: [UInt8])
    case memoryWaitRevC
    case memoryWaitRevD
    case nopRevD
    case stopRevD

    /// Decodes an AGX3 6-bit unsigned float literal (`byte & 0x81 == 0x81`).
    public static func floatLiteralValue(_ byte: UInt8) -> Float? {
        guard (byte & 0x81) == 0x81 else { return nil }
        let exp = UInt32((byte >> 4) & 0x7)
        let mant = Float((byte >> 1) & 0x7)
        if exp == 0 { return mant / 32.0 }
        let scale = Float(bitPattern: (124 + exp) << 23)
        return (1.0 + mant / 8.0) * scale
    }

    /// Exact inverse of `floatLiteralValue(_:)`; returns `nil` if `value` is not one of the 64 literals.
    public static func encodeFloatLiteral(_ value: Float) -> UInt8? {
        guard value.isFinite, value.sign == .plus else { return nil }
        for idx: UInt8 in 0 ..< 64 {
            let byte = 0x81 | (idx << 1)
            if floatLiteralValue(byte)?.bitPattern == value.bitPattern { return byte }
        }
        return nil
    }

    /// Decodes one recognised AGX3 instruction at `offset` inside `bytes`, returning `(inst, length)`.
    public static func decode(
        _ bytes: [UInt8],
        at offset: Int,
        revision: AGXRevision = .agx3RevA
    ) -> (AGX3Instruction, Int)? {
        switch revision {
            case .agx3RevC:
                return decodeRevC(bytes, at: offset)
            case .agx3RevD:
                return decodeRevD(bytes, at: offset)
            default:
                return decodeControlAndSimd(bytes, at: offset)
                    ?? decodeMemoryAndMatrix(bytes, at: offset)
                    ?? decodeALU(bytes, at: offset)
        }
    }

    /// Encodes this AGX3 instruction back to exact hardware machine-code bytes.
    // @dl:accept -- exhaustive per-opcode AGX3 hardware byte encoder; parallel switch arms reflect orthogonal ISA classes
    public func encode() -> [UInt8] {
        if let revCD = encodeRevCD() { return revCD }
        switch self {
            case .binaryFloatReg(let op, let a, let b, let neg):
                return [0x09, a, op == .mul ? 0x1d : 0x1c, b, 0x00, neg ? 0xc8 : 0xc0]
            case .binaryFloatImm(let op, let lit, let src):
                return [0x09, lit, op == .mul ? 0x15 : 0x14, src, 0x80, 0xc0]
            case .fma32(let payload):
                return [0x09] + payload + [0xc0]
            case .minMaxFloat(let op, let a, let b):
                return [0x12, a, 0x1e, b, op == .min ? 0x01 : 0x00, 0xc0]
            case .bitwise(let op, let a, let b):
                let (opByte, s4, s5): (UInt8, UInt8, UInt8) =
                    switch op {
                        case .xor: (0x1e, 0x02, 0x08)
                        case .and: (0x1f, 0x00, 0x00)
                        case .or: (0x1f, 0x02, 0x08)
                    }
                return [0x0b, a, opByte, b, s4, s5, 0x00, 0x80, 0x00, 0x00]
            case .simdgroupMma(_, let raw), .deviceLoad(_, let raw), .deviceStore(_, let raw), .rayTrace(let raw):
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
                return scope == .threadgroup
                    ? [0x07, 0x04, 0x54, 0x61, 0x09, 0x00]
                    : [0x07, 0x04, 0x54, 0x85, 0x08, 0x00]
            case .wait(let mask): return [0x06, mask]
            case .stop: return [0x0e, 0x00]
            default: return []
        }
    }
}
