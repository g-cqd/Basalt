import BasaltCore

import struct Foundation.Data

extension ANEFullTransformerProgram.Builder {
    static func isNativeInt4Quantisation(_ q: QuantisationScheme) -> Bool {
        switch q {
            case .q4_0, .q4_1, .q4_K, .iq4_NL, .iq4_XS: true
            default: false
        }
    }

    private static func quantiseRowsPerChannel(
        _ view: TensorView, outC: Int, inC: Int, maxCode: Float, capacity: Int,
        packRow: (ArraySlice<Float>, Float, inout Data) -> Void
    ) throws(EngineError) -> (quantised: Data, scales: [UInt16]) {
        let floats = try view.materialisedFloat32()
        var qData = Data(capacity: capacity)
        var sBits = [UInt16](repeating: 0, count: outC)
        for r in 0 ..< outC {
            let base = r * inC
            let slice = floats[base ..< (base + inC)]
            var peak: Float = 0
            for v in slice { peak = Swift.max(peak, abs(v)) }
            let sc16 = Float16(peak / maxCode)
            sBits[r] = sc16.bitPattern
            let inv = Float(sc16) > 0 ? 1.0 / Float(sc16) : 0
            packRow(slice, inv, &qData)
        }
        return (qData, sBits)
        // @dl:accept -- INT8 and INT4 row packers share quantiseRowsPerChannel and differ in element width
    }

    // @dl:accept -- INT8 and INT4 packers share quantiseRowsPerChannel and differ in element width & nibble bit-packing
    static func packInt8PerChannelBits(
        _ view: TensorView, outC: Int, inC: Int
    ) throws(EngineError) -> (quantised: Data, scales: [UInt16]) {
        try quantiseRowsPerChannel(
            view, outC: outC, inC: inC, maxCode: 127.0, capacity: outC * inC
        ) { slice, inv, qData in
            for v in slice {
                let q = (v * inv).rounded(.toNearestOrAwayFromZero)
                qData.append(UInt8(bitPattern: Int8(Swift.min(Swift.max(q, -127), 127))))
            }
        }
    }

    /// Packs row-major `[outC, inC]` weights into per-output-channel symmetric signed 4-bit
    /// two's-complement nibbles (`[-7, +7]`, lo nibble = even col, hi nibble = odd col) plus
    /// `outC` FP16 scale bit patterns for ANE's native 4-bit LUT banks (`0x45`).
    static func packInt4PerChannel(
        _ view: TensorView, outC: Int, inC: Int
    ) throws(EngineError) -> (quantised: Data, scales: [UInt16]) {
        try quantiseRowsPerChannel(
            view, outC: outC, inC: inC, maxCode: 7.0, capacity: (outC * inC) / 2
        ) { slice, inv, qData in
            var idx = slice.startIndex
            while idx < slice.endIndex {
                let q0 = (slice[idx] * inv).rounded(.toNearestOrAwayFromZero)
                let q1 = (slice[idx + 1] * inv).rounded(.toNearestOrAwayFromZero)
                let n0 = UInt8(bitPattern: Int8(Swift.min(Swift.max(q0, -7), 7))) & 0x0f
                let n1 = UInt8(bitPattern: Int8(Swift.min(Swift.max(q1, -7), 7))) & 0x0f
                qData.append(n0 | (n1 << 4))
                idx += 2
            }
        }
    }

    static func packInt8PerChannel(
        _ view: TensorView, outC: Int, inC: Int
    ) throws(EngineError) -> (Data, Data) {
        let (qData, sBits) = try packInt8PerChannelBits(view, outC: outC, inC: inC)
        return (qData, sBits.withUnsafeBytes { raw in unsafe Data(raw) })
    }
}
