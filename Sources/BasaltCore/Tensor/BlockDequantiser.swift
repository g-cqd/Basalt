import Foundation

#if canImport(al_bundle)
    internal import al_bundle
#endif

/// Unpacks block-quantised weights into fp32, matching `ggml`'s layouts byte for byte. Layouts are stated as arithmetic on offsets rather than as Swift structs so nothing depends on Swift's layout rules agreeing with the file's — `block_q6_K` ends with an fp16 after 208 bytes of integers, and a struct field here would be aligned differently and read every tensor wrong.
public enum BlockDequantiser {
    private static func validateScheme(_ scheme: QuantisationScheme) throws(EngineError) {
        switch scheme {
            case .none(.float32), .none(.float16), .none(.bfloat16),
                .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q2_K, .q3_K, .q4_K, .q5_K, .q6_K,
                .iq2_S, .iq3_XXS, .iq3_S, .iq4_NL, .iq4_XS, .mxfp4, .nvfp4, .tq1_0, .tq2_0:
                return
            case .none(let type):
                throw EngineError.unsupportedQuantisation(
                    "dequantise \(type.rawValue) is not implemented")
            case .mlxAffine(let bits, _):
                guard bits > 0, bits <= 8, 32 % bits == 0 else {
                    throw EngineError.unsupportedQuantisation("MLX affine at \(bits) bits")
                }
            case .kivi4, .kivi2, .tq4, .tq2:
                throw EngineError.unsupportedQuantisation(
                    "KIVI (\(scheme)) is an asymmetric KV-cache storage scheme, not a flat weight tensor")
            case .opaque(let name, _, _):
                throw EngineError.unsupportedQuantisation(name)
        }
    }

    public static func dequantise(
        _ view: TensorView, into output: inout MutableTensor
    ) throws(EngineError) {
        guard output.elementCount == view.elementCount else {
            throw EngineError.shapeMismatch(
                expected: [view.elementCount], actual: [output.elementCount])
        }
        guard output.dataType == .float32 else {
            throw EngineError.unsupportedQuantisation(
                "dequantise target must be f32, got \(output.dataType.rawValue)")
        }
        let scheme = view.quantisation
        let count = view.elementCount
        try validateScheme(scheme)

        // MLX keeps scales/biases in sibling tensors and needs three spans; handled separately so the common path below stays a single walk of one mapping.
        if case .mlxAffine(let bits, let groupSize) = scheme {
            let done: Void? = view.withPlaneSpans { scales, biases in
                view.withRawSpan { source in
                    output.withMutableSpan(of: Float.self) { destination in
                        dequantiseMLXAffine(
                            source, scales: scales, biases: biases, into: &destination,
                            layout: (bits: bits, groupSize: groupSize, groups: count / groupSize))
                    }
                }
            }
            guard done != nil else {
                throw EngineError.unsupportedQuantisation(
                    "MLX affine tensor \(view.descriptor.name) has no scale or bias plane")
            }
            return
        }

        // One borrow of the whole tensor rather than one per block: the spans carry their own bounds, so every load below is checked without re-deriving it 256 times per super-block.
        view.withRawSpan { source in
            output.withMutableSpan(of: Float.self) { destination in
                switch scheme {
                    case .none(.float16):
                        for index in 0 ..< count {
                            destination[index] = Float(
                                unsafe source.unsafeLoadUnaligned(
                                    fromByteOffset: index * 2, as: Float16.self))
                        }
                    case .none(.bfloat16):
                        // bf16 is fp32 with the low mantissa dropped, so widening is a shift (no exponent rebiasing) and every value round-trips exactly.
                        for index in 0 ..< count {
                            let bits = unsafe source.unsafeLoadUnaligned(
                                fromByteOffset: index * 2, as: UInt16.self)
                            destination[index] = Float(bitPattern: UInt32(UInt16(littleEndian: bits)) << 16)
                        }
                    case .q4_0: dequantiseQ4_0(source, into: &destination, blocks: count / 32)
                    case .q4_1: dequantiseQ4_1(source, into: &destination, blocks: count / 32)
                    case .q5_0: dequantiseQ5_0(source, into: &destination, blocks: count / 32)
                    case .q5_1: dequantiseQ5_1(source, into: &destination, blocks: count / 32)
                    case .q8_0: dequantiseQ8_0(source, into: &destination, blocks: count / 32)
                    case .q2_K: dequantiseQ2_K(source, into: &destination, blocks: count / 256)
                    case .q3_K: dequantiseQ3_K(source, into: &destination, blocks: count / 256)
                    case .q4_K: dequantiseQ4_K(source, into: &destination, blocks: count / 256)
                    case .q5_K: dequantiseQ5_K(source, into: &destination, blocks: count / 256)
                    case .q6_K: dequantiseQ6_K(source, into: &destination, blocks: count / 256)
                    case .iq2_S: dequantiseIQ2_S(source, into: &destination, blocks: count / 256)
                    case .iq3_XXS: dequantiseIQ3_XXS(source, into: &destination, blocks: count / 256)
                    case .iq3_S: dequantiseIQ3_S(source, into: &destination, blocks: count / 256)
                    case .iq4_NL: dequantiseIQ4_NL(source, into: &destination, blocks: count / 32)
                    case .iq4_XS: dequantiseIQ4_XS(source, into: &destination, blocks: count / 256)
                    case .mxfp4: dequantiseMXFP4(source, into: &destination, blocks: count / 32)
                    case .nvfp4: dequantiseNVFP4(source, into: &destination, blocks: count / 64)
                    case .tq1_0: dequantiseTQ1_0(source, into: &destination, blocks: count / 256)
                    case .tq2_0: dequantiseTQ2_0(source, into: &destination, blocks: count / 256)
                    default:
                        for index in 0 ..< count {
                            destination[index] = unsafe source.unsafeLoadUnaligned(
                                fromByteOffset: index * 4, as: Float.self)
                        }
                }
            }
        }
    }

    /// `loadUnaligned` rather than a typed pointer: every `ggml` block puts its scale at an offset that isn't a multiple of 2 for at least one type (`block_q6_K`'s `d` at byte 208 of 210, `block_q4_K`'s `dmin` at byte 2), and a typed load at a misaligned address is undefined behaviour even where the hardware forgives it.
    @inline(__always)
    static func half(_ source: RawSpan, _ offset: Int) -> Float {
        Float(unsafe source.unsafeLoadUnaligned(fromByteOffset: offset, as: Float16.self))
    }

    @inline(__always)
    static func byte(_ source: RawSpan, _ offset: Int) -> UInt8 {
        unsafe source.unsafeLoad(fromByteOffset: offset, as: UInt8.self)
    }

    #if canImport(al_bundle)
        struct AlBlockLayout {
            let maxBlocks: Int
            let blockBytes: Int
            let elementsPerBlock: Int
        }

        /// Dispatches a verified `CAlBasalt` block dequantizer only after checking overflow-safe lengths,
        /// strict pointer disjointness (`[sAddr, sEnd) ∩ [dAddr, dEnd) == ∅`), and exact `outLen == expected`.
        /// Returns `false` (falling back cleanly to Swift) if buffers overlap, overflow, or fail validation.
        @inline(__always)
        static func alDequant(
            _ source: RawSpan,
            into destination: inout MutableSpan<Float>,
            blocks: Int,
            layout: AlBlockLayout,
            _ kernel: (UnsafePointer<UInt8>?, Int, UnsafeMutablePointer<Float>?, Int, UnsafeMutablePointer<Int>?, Int)
                -> Int32
        ) -> Bool {
            guard blocks > 0, blocks <= layout.maxBlocks,
                let requiredBytes = AlBasaltBridge.checkedByteCount(blocks, stride: layout.blockBytes),
                let expectedElements = AlBasaltBridge.checkedByteCount(blocks, stride: layout.elementsPerBlock),
                let destByteCount = AlBasaltBridge.checkedByteCount(
                    expectedElements, stride: MemoryLayout<Float>.stride)
            else { return false }
            return source.withUnsafeBytes { sRaw in
                destination.withUnsafeMutableBufferPointer { dBuf in
                    guard sRaw.count >= requiredBytes, dBuf.count >= expectedElements,
                        let sRawBase = sRaw.baseAddress,
                        let dPtr = dBuf.baseAddress
                    else { return false }
                    // Enforce strict non-aliasing across the C11 FFI boundary (`AL_COUNTED_BY` disjointness).
                    let sAddr = UInt(bitPattern: sRawBase)
                    let dAddr = UInt(bitPattern: dPtr)
                    let (sEnd, sOv) = sAddr.addingReportingOverflow(UInt(requiredBytes))
                    let (dEnd, dOv) = dAddr.addingReportingOverflow(UInt(destByteCount))
                    guard !sOv, !dOv, sEnd <= dAddr || dEnd <= sAddr else { return false }
                    let sPtr = unsafe sRawBase.assumingMemoryBound(to: UInt8.self)
                    var outLen = 0
                    // SAFETY: `sPtr` (`requiredBytes` bytes) and `dPtr` (`expectedElements` floats) are verified
                    // non-null, bounds-checked, non-overlapping, and live for the entire synchronous C call.
                    let rc = unsafe kernel(sPtr, requiredBytes, dPtr, expectedElements, &outLen, blocks)
                    return rc == 1 && outLen == expectedElements
                }
            }
        }
    #endif

    /// `block_q4_0`: `{ half d; uint8 qs[16]; }`, 18 bytes. The two nibbles of each byte are *not* adjacent weights: low nibbles fill the first sixteen outputs, high nibbles the next sixteen.
    static func dequantiseQ4_0(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        #if canImport(al_bundle)
            if unsafe alDequant(
                source, into: &destination, blocks: blocks,
                layout: AlBlockLayout(maxBlocks: 131_072, blockBytes: 18, elementsPerBlock: 32),
                { unsafe al_basalt_dequant_q4_0_f32($0, $1, $2, $3, $4, $5) })
            {
                return
            }
        #endif
        for block in 0 ..< blocks {
            let base = block * 18
            let scale = half(source, base)
            let out = block * 32
            for index in 0 ..< 16 {
                let packed = byte(source, base + 2 + index)
                destination[out + index] = Float(Int(packed & 0x0F) - 8) * scale
                destination[out + 16 + index] = Float(Int(packed >> 4) - 8) * scale
            }
        }
    }

    /// `block_q4_1`: `{ half d; half m; uint8 qs[16]; }`, 20 bytes. llama.cpp mixes this into `Q4_0`/`Q4_K` builds for the token embedding, so a loader that only implements the type named on the tin cannot read its own files.
    static func dequantiseQ4_1(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        #if canImport(al_bundle)
            if unsafe alDequant(
                source, into: &destination, blocks: blocks,
                layout: AlBlockLayout(maxBlocks: 131_072, blockBytes: 20, elementsPerBlock: 32),
                { unsafe al_basalt_dequant_q4_1_f32($0, $1, $2, $3, $4, $5) })
            {
                return
            }
        #endif
        for block in 0 ..< blocks {
            let base = block * 20
            let scale = half(source, base)
            let offset = half(source, base + 2)
            let out = block * 32
            for index in 0 ..< 16 {
                let packed = byte(source, base + 4 + index)
                destination[out + index] = Float(packed & 0x0F) * scale + offset
                destination[out + 16 + index] = Float(packed >> 4) * scale + offset
            }
        }
    }

    /// `block_q5_0`: `{ half d; uint8 qh[4]; uint8 qs[16]; }`, 22 bytes. Weight `j`'s fifth bit is bit `j` of the plane for the first sixteen weights, bit `j+16` for the second sixteen.
    static func dequantiseQ5_0(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        #if canImport(al_bundle)
            if unsafe alDequant(
                source, into: &destination, blocks: blocks,
                layout: AlBlockLayout(maxBlocks: 131_072, blockBytes: 22, elementsPerBlock: 32),
                { unsafe al_basalt_dequant_q5_0_f32($0, $1, $2, $3, $4, $5) })
            {
                return
            }
        #endif
        for block in 0 ..< blocks {
            let base = block * 22
            let scale = half(source, base)
            let plane = unsafe source.unsafeLoadUnaligned(fromByteOffset: base + 2, as: UInt32.self)
            let out = block * 32
            for index in 0 ..< 16 {
                let packed = byte(source, base + 6 + index)
                let lowBit = Int((plane >> UInt32(index)) & 1) << 4
                let highBit = Int((plane >> UInt32(index + 16)) & 1) << 4
                destination[out + index] =
                    Float((Int(packed & 0x0F) | lowBit) - 16) * scale
                destination[out + 16 + index] =
                    Float((Int(packed >> 4) | highBit) - 16) * scale
            }
        }
    }

    /// `block_q5_1`: `{ half d; half m; uint8 qh[4]; uint8 qs[16]; }`, 24 bytes.
    static func dequantiseQ5_1(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        #if canImport(al_bundle)
            if unsafe alDequant(
                source, into: &destination, blocks: blocks,
                layout: AlBlockLayout(maxBlocks: 131_072, blockBytes: 24, elementsPerBlock: 32),
                { unsafe al_basalt_dequant_q5_1_f32($0, $1, $2, $3, $4, $5) })
            {
                return
            }
        #endif
        for block in 0 ..< blocks {
            let base = block * 24
            let scale = half(source, base)
            let offset = half(source, base + 2)
            let plane = unsafe source.unsafeLoadUnaligned(fromByteOffset: base + 4, as: UInt32.self)
            let out = block * 32
            for index in 0 ..< 16 {
                let packed = byte(source, base + 8 + index)
                let lowBit = Int((plane >> UInt32(index)) & 1) << 4
                let highBit = Int((plane >> UInt32(index + 16)) & 1) << 4
                destination[out + index] =
                    Float(Int(packed & 0x0F) | lowBit) * scale + offset
                destination[out + 16 + index] =
                    Float(Int(packed >> 4) | highBit) * scale + offset
            }
        }
    }

    /// `block_q8_0`: `{ half d; int8 qs[32]; }`, 34 bytes.
    static func dequantiseQ8_0(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        #if canImport(al_bundle)
            if unsafe alDequant(
                source, into: &destination, blocks: blocks,
                layout: AlBlockLayout(maxBlocks: 131_072, blockBytes: 34, elementsPerBlock: 32),
                { unsafe al_basalt_dequant_q8_0_f32($0, $1, $2, $3, $4, $5) })
            {
                return
            }
        #endif
        for block in 0 ..< blocks {
            let base = block * 34
            let scale = half(source, base)
            let out = block * 32
            for index in 0 ..< 32 {
                let quant = Int8(bitPattern: byte(source, base + 2 + index))
                destination[out + index] = Float(quant) * scale
            }
        }
    }
}
