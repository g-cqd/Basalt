// MARK: - AGX3 RevA/RevB (M3, M4, A17 Pro, A18), RevC (M5, A19 Pro) & RevD (M6, A20) Decoders

extension AGX3Instruction {
    static func decodeControlAndSimd(_ b: [UInt8], at i: Int) -> (Self, Int)? {
        let rem = b.count - i
        guard rem >= 2 else { return nil }
        if b[i] == 0x0e, b[i + 1] == 0x00 { return (.stop, 2) }
        if b[i] == 0x06 { return (.wait(mask: b[i + 1]), 2) }
        if rem >= 6, b[i] == 0x07, b[i + 1] == 0x04, b[i + 2] == 0x54, b[i + 5] == 0x00 {
            if b[i + 3] == 0x61, b[i + 4] == 0x09 { return (.barrier(scope: .threadgroup), 6) }
            if b[i + 3] == 0x85, b[i + 4] == 0x08 { return (.barrier(scope: .device), 6) }
        }
        if rem >= 8, b[i + 7] == 0x12, let op = decodeSimdReduceOp(b[i], b[i + 1], b[i + 6]) {
            return (.simdReduce(op: op, routing: Array(b[(i + 2) ..< (i + 6)])), 8)
        }
        if rem >= 10, b[i + 7] == 0x2c, b[i + 8] == 0x04, b[i + 9] == 0x00, (b[i + 6] & 1) == 0,
            let mode = decodeSimdShuffleMode(b[i], b[i + 1])
        {
            return (.simdShuffle(mode: mode, routing: Array(b[(i + 2) ..< (i + 6)]), lane: b[i + 6] >> 1), 10)
        }
        return nil
    }

    static func decodeMemoryAndMatrix(_ b: [UInt8], at i: Int) -> (Self, Int)? {
        let rem = b.count - i
        if rem >= 14, b[i] == 0x67, b[i + 6] == 0x20, b[i + 5] == 1 || b[i + 5] == 2 || b[i + 5] == 4 {
            return (.deviceLoad(words: b[i + 5], raw: Array(b[i ..< (i + 14)])), 14)
        }
        if rem >= 14, b[i] == 0xe7, b[i + 6] == 0x21, b[i + 5] == 1 || b[i + 5] == 2 || b[i + 5] == 4 {
            return (.deviceStore(words: b[i + 5], raw: Array(b[i ..< (i + 14)])), 14)
        }
        if rem >= 14, b[i] == 0x5f, b[i + 1] == 0x02, b[i + 2] == 0x04 || b[i + 2] == 0x54 || b[i + 2] == 0x56 {
            return (.rayTrace(raw: Array(b[i ..< (i + 14)])), 14)
        }
        if rem >= 12, b[i] == 0xcf, (b[i + 2] & 0xfc) == 0x54,
            let dtype = decodeMatrixDtype(b[i + 1], b[i + 5] & 0x0c, b[i + 11])
        {
            return (.simdgroupMma(dtype: dtype, raw: Array(b[i ..< (i + 12)])), 12)
        }
        return nil
    }

    static func decodeALU(_ b: [UInt8], at i: Int) -> (Self, Int)? {
        let rem = b.count - i
        if rem >= 8, b[i] == 0x09, b[i + 2] == 0x1e, b[i + 7] == 0xc0 {
            return (.fma32(payload: Array(b[(i + 1) ..< (i + 7)])), 8)
        }
        if rem >= 6, b[i] == 0x09 { return decodeFloat09(b, at: i) }
        if rem >= 6, b[i] == 0x12, b[i + 2] == 0x1e, b[i + 5] == 0xc0, b[i + 4] == 0x00 || b[i + 4] == 0x01 {
            return (.minMaxFloat(op: b[i + 4] == 0x01 ? .min : .max, srcA: b[i + 1], srcB: b[i + 3]), 6)
        }
        if rem >= 10, b[i] == 0x0b, b[i + 6] == 0x00, b[i + 7] == 0x80,
            let op = decodeBitwiseOp(b[i + 2], b[i + 4], b[i + 5])
        {
            return (.bitwise(op: op, srcA: b[i + 1], srcB: b[i + 3]), 10)
        }
        return nil
    }

    // MARK: - M5 / A19 Pro (AGX3-RevC, MTLGPUFamily.apple10)

    static func decodeRevC(_ b: [UInt8], at i: Int) -> (Self, Int)? {
        let rem = b.count - i
        guard rem >= 2 else { return nil }
        if b[i] == 0x0e, b[i + 1] == 0x00 { return (.stop, 2) }
        if b[i] == 0x06 { return (.wait(mask: b[i + 1]), 2) }
        if let bar = decodeCompactBarrier(b, at: i) { return bar }
        if rem >= 6, b[i] == 0x41, b[i + 1] == 0x00, b[i + 2] == 0x80,
            b[i + 3] == 0x00, b[i + 4] == 0x00, b[i + 5] == 0x00
        {
            return (.memoryWaitRevC, 6)
        }
        if rem >= 14, b[i] == 0x2f, b[i + 1] == 0x00, b[i + 2] == 0x05, b[i + 3] == 0xcb {
            return (.simdgroupMmaRevCD(raw: Array(b[i ..< (i + 14)])), 14)
        }
        if rem >= 10, b[i] == 0x2f || b[i] == 0x27, b[i + 1] == 0x00, b[i + 4] == 0x27, b[i + 5] == 0x80,
            let op = decodeRevCSimdReduceOp(b[i + 6])
        {
            return (.simdReduceRevC(op: op, raw: Array(b[i ..< (i + 10)])), 10)
        }
        if rem >= 10, b[i] == 0x2f, b[i + 1] == 0x00, b[i + 2] == 0x21, b[i + 3] == 0x1a, b[i + 6] == 0xa9 {
            return (.simdShuffleRevCD(raw: Array(b[i ..< (i + 10)])), 10)
        }
        // RevC (M5) 8-byte device load (b1=0x00) / store (b1=0x04): b2=0x03, b3 = words << 1 (0x02/0x04/0x08).
        if rem >= 8, b[i] == 0x0f || b[i] == 0x2f, b[i + 1] == 0x00 || b[i + 1] == 0x04,
            b[i + 2] == 0x03, b[i + 3] == 0x02 || b[i + 3] == 0x04 || b[i + 3] == 0x08
        {
            let words = b[i + 3] >> 1
            let raw = Array(b[i ..< (i + 8)])
            return (
                b[i + 1] == 0x04 ? .deviceStoreRevC(words: words, raw: raw) : .deviceLoadRevC(words: words, raw: raw),
                8
            )
        }
        return nil
    }

    // MARK: - M6 / A20 (AGX3-RevD, MTLGPUFamily.apple11)

    static func decodeRevD(_ b: [UInt8], at i: Int) -> (Self, Int)? {
        decodeRevDControlAndMatrix(b, at: i) ?? decodeRevDALU(b, at: i)
    }

    private static func decodeRevDControlAndMatrix(_ b: [UInt8], at i: Int) -> (Self, Int)? {
        let rem = b.count - i
        guard rem >= 2 else { return nil }
        if b[i] == 0x08, b[i + 1] == 0x04 { return (.stopRevD, 2) }
        if b[i] == 0x08, b[i + 1] == 0x00 { return (.nopRevD, 2) }
        if b[i] == 0x68, b[i + 1] == 0x00 { return (.memoryWaitRevD, 2) }
        if let bar = decodeCompactBarrier(b, at: i) { return bar }
        if rem >= 14, b[i] == 0x27, b[i + 1] == 0x04, b[i + 2] == 0x05, b[i + 3] == 0xcb {
            return (.simdgroupMmaRevCD(raw: Array(b[i ..< (i + 14)])), 14)
        }
        if rem >= 10, b[i] == 0x27, b[i + 1] == 0x04, b[i + 2] == 0x21, b[i + 3] == 0x1a, b[i + 6] == 0xa9 {
            return (.simdShuffleRevCD(raw: Array(b[i ..< (i + 10)])), 10)
        }
        if rem >= 6, b[i] == 0x6b, b[i + 1] == 0x01, (b[i + 4] & 0xfe) == 0x46,
            let op = decodeRevDSimdReduceOp(b[i + 5])
        {
            return (.simdReduceRevD(op: op, routing: [b[i + 2], b[i + 3]]), 6)
        }
        // RevD (M6) 10-byte device load (b0=0x29,b2=0x00) / store (b0=0xa9|0x89,b2=0x04): b3 = (words << 1) | 1.
        if rem >= 10, b[i + 1] == 0x01, b[i + 3] == 0x03 || b[i + 3] == 0x05 || b[i + 3] == 0x09 {
            let words = (b[i + 3] - 1) >> 1
            if b[i] == 0x29, b[i + 2] == 0x00 {
                return (.deviceLoadRevD(words: words, raw: Array(b[i ..< (i + 10)])), 10)
            }
            if b[i] == 0xa9 || b[i] == 0x89, b[i + 2] == 0x04 {
                return (.deviceStoreRevD(words: words, raw: Array(b[i ..< (i + 10)])), 10)
            }
        }
        return nil
    }

    private static func decodeRevDALU(_ b: [UInt8], at i: Int) -> (Self, Int)? {
        let rem = b.count - i
        if rem >= 8, b[i] == 0xe5 || b[i] == 0xed, b[i + 1] == 0x01,
            b[i + 4] == 0x01, b[i + 5] == 0x00 || b[i + 5] == 0x20, b[i + 6] == 0x01, b[i + 7] == 0x00
        {
            return (
                .binaryFloatRevD(
                    op: b[i] == 0xed ? .mul : .add,
                    srcA: b[i + 2],
                    srcB: b[i + 3],
                    negateSrcB: b[i + 5] == 0x20
                ),
                8
            )
        }
        if rem >= 8, b[i] == 0xa5, b[i + 1] == 0x01, b[i + 4] == 0x01, b[i + 5] == 0x08,
            b[i + 6] == 0x01, b[i + 7] == 0x00, floatLiteralValue(b[i + 2]) != nil
        {
            return (.binaryFloatImmRevD(literal: b[i + 2], src: b[i + 3]), 8)
        }
        if rem >= 8, b[i] == 0xf5, b[i + 1] == 0x01, b[i + 6] == 0x01, b[i + 7] == 0x00 {
            return (.fma32RevD(srcA: b[i + 2], srcB: b[i + 3], tail: [b[i + 4], b[i + 5]]), 8)
        }
        if rem >= 4, b[i] == 0xc2, b[i + 1] == 0x02, b[i + 2] == 0x21 || b[i + 2] == 0x01, b[i + 3] == 0x04 {
            return (.minMaxFloatRevD(op: b[i + 2] == 0x21 ? .min : .max), 4)
        }
        if rem >= 8, b[i] == 0xe3, b[i + 1] == 0x00, b[i + 6] == 0x00, b[i + 7] == 0x00,
            let op = decodeRevDBitwiseOp(b[i + 4], b[i + 5])
        {
            return (.bitwiseRevD(op: op, raw: Array(b[i ..< (i + 8)])), 8)
        }
        return nil
    }

    func encodeRevCD() -> [UInt8]? {
        switch self {
            case .barrierCompact(let scope):
                return scope == .threadgroup
                    ? [0x27, 0x51, 0x00, 0x06, 0x00, 0x00]
                    : [0x0f, 0x69, 0x00, 0x06, 0x00, 0x00]
            case .simdReduceRevC(_, let raw), .simdShuffleRevCD(let raw),
                .simdgroupMmaRevCD(let raw), .bitwiseRevD(_, let raw),
                .deviceLoadRevC(_, let raw), .deviceStoreRevC(_, let raw),
                .deviceLoadRevD(_, let raw), .deviceStoreRevD(_, let raw):
                return raw
            case .simdReduceRevD(let op, let routing):
                let tag: UInt8 =
                    switch op {
                        case .sum: 0xa0
                        case .product: 0xb0
                        case .min: 0xc0
                        case .max: 0xd0
                    }
                return [0x6b, 0x01, routing[0], routing[1], 0x47, tag]
            case .binaryFloatRevD(let op, let a, let b, let neg):
                return [op == .mul ? 0xed : 0xe5, 0x01, a, b, 0x01, neg ? 0x20 : 0x00, 0x01, 0x00]
            case .binaryFloatImmRevD(let lit, let src):
                return [0xa5, 0x01, lit, src, 0x01, 0x08, 0x01, 0x00]
            case .fma32RevD(let a, let b, let tail):
                return [0xf5, 0x01, a, b, tail[0], tail[1], 0x01, 0x00]
            case .minMaxFloatRevD(let op):
                return [0xc2, 0x02, op == .min ? 0x21 : 0x01, 0x04]
            case .memoryWaitRevC: return [0x41, 0x00, 0x80, 0x00, 0x00, 0x00]
            case .memoryWaitRevD: return [0x68, 0x00]
            case .nopRevD: return [0x08, 0x00]
            case .stopRevD: return [0x08, 0x04]
            default: return nil
        }
    }

    private static func decodeCompactBarrier(_ b: [UInt8], at i: Int) -> (Self, Int)? {
        guard b.count - i >= 6, b[i + 2] == 0x00, b[i + 3] == 0x06, b[i + 4] == 0x00, b[i + 5] == 0x00 else {
            return nil
        }
        if b[i] == 0x27, b[i + 1] == 0x51 { return (.barrierCompact(scope: .threadgroup), 6) }
        if b[i] == 0x0f, b[i + 1] == 0x69 { return (.barrierCompact(scope: .device), 6) }
        return nil
    }

    private static func decodeRevCSimdReduceOp(_ tag: UInt8) -> SimdReduceOp? {
        switch tag {
            case 0xac: return .sum
            case 0xad: return .product
            case 0xab: return .min
            case 0xaf: return .max
            default: return nil
        }
    }

    private static func decodeRevDSimdReduceOp(_ tag: UInt8) -> SimdReduceOp? {
        switch tag {
            case 0xa0: return .sum
            case 0xb0: return .product
            case 0xc0: return .min
            case 0xd0: return .max
            default: return nil
        }
    }

    private static func decodeRevDBitwiseOp(_ b4: UInt8, _ b5: UInt8) -> BitwiseOp? {
        switch (b4, b5) {
            case (0x81, 0x00): return .xor
            case (0xc1, 0x00): return .and
            case (0xc1, 0x40): return .or
            default: return nil
        }
    }

    private static func decodeSimdReduceOp(_ b0: UInt8, _ b1: UInt8, _ b6: UInt8) -> SimdReduceOp? {
        switch (b0, b1, b6) {
            case (0x3f, 0x06, 0x14): return .sum
            case (0xbf, 0x06, 0x14): return .product
            case (0xbf, 0x05, 0x08): return .min
            case (0xbf, 0x07, 0x08): return .max
            default: return nil
        }
    }

    private static func decodeSimdShuffleMode(_ b0: UInt8, _ b1: UInt8) -> SimdShuffleMode? {
        switch (b0, b1) {
            case (0xc7, 0x04): return .simdXor
            case (0xc7, 0x00): return .quadXor
            case (0x47, 0x04): return .broadcast
            default: return nil
        }
    }

    private static func decodeMatrixDtype(_ b1: UInt8, _ b5: UInt8, _ b11: UInt8) -> MatrixDtype? {
        switch (b1, b5, b11) {
            case (0x02, 0x08, 0x01): return .halfToFloat
            case (0x00, 0x08, 0x00): return .halfToHalf
            case (0x02, 0x04, 0x01): return .floatToFloat
            default: return nil
        }
    }

    private static func decodeFloat09(_ b: [UInt8], at i: Int) -> (Self, Int)? {
        let b2 = b[i + 2]
        let b4 = b[i + 4]
        let b5 = b[i + 5]
        if b2 == 0x1c || b2 == 0x1d, b4 == 0x00, (b5 & 0xf7) == 0xc0 {
            return (
                .binaryFloatReg(
                    op: b2 == 0x1d ? .mul : .add,
                    srcA: b[i + 1],
                    srcB: b[i + 3],
                    negateSrcB: (b5 & 0x08) != 0
                ),
                6
            )
        }
        if b2 == 0x14 || b2 == 0x15, b4 == 0x80, b5 == 0xc0, floatLiteralValue(b[i + 1]) != nil {
            return (.binaryFloatImm(op: b2 == 0x15 ? .mul : .add, literal: b[i + 1], src: b[i + 3]), 6)
        }
        return nil
    }

    private static func decodeBitwiseOp(_ b2: UInt8, _ b4: UInt8, _ b5: UInt8) -> BitwiseOp? {
        switch (b2, b4, b5) {
            case (0x1e, 0x02, 0x08): return .xor
            case (0x1f, 0x00, 0x00): return .and
            case (0x1f, 0x02, 0x08): return .or
            default: return nil
        }
    }
}
