import Foundation

/// Unpacks block-quantised weights into fp32.
///
/// Lives beside ``QuantisationScheme`` rather than in either the format or the
/// backend target because both halves need it and neither owns it: a loader
/// must be able to prove a file decodes, and every backend needs a fallback for
/// a packing its kernels cannot read directly. One implementation means one
/// place for a layout bug to hide.
///
/// The layouts are `ggml`'s, byte for byte. They are stated here as arithmetic
/// on offsets rather than as C structs so that nothing depends on Swift's
/// layout rules agreeing with the file's — `block_q6_K` in particular ends with
/// an fp16 after 208 bytes of integers, and any language that aligned that
/// field would read every tensor wrong.
///
/// - Complexity: O(*n*) in weights, one pass, no allocation beyond the output.
public enum BlockDequantiser {
    /// Unpacks `view` into `output`.
    ///
    /// - Throws: ``EngineError/unsupportedQuantisation(_:)`` for a packing this
    ///   build does not implement, or ``EngineError/shapeMismatch(expected:actual:)``
    ///   when the output is not the tensor's element count.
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
        // Every reason to refuse is settled before a pointer exists, so the
        // unsafe region below cannot throw. Typed throws do not survive
        // `withUnsafeBytes`, which is `rethrows` over `any Error`; hoisting the
        // validation keeps the error type precise instead of widening it.
        switch scheme {
        case .none(.float32), .none(.float16), .none(.bfloat16),
            .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q3_K, .q4_K, .q5_K, .q6_K,
            .iq2_S, .iq3_XXS, .iq3_S, .iq4_XS:
            break
        case .none(let type):
            throw EngineError.unsupportedQuantisation(
                "dequantise \(type.rawValue) is not implemented")
        case .mlxAffine(let bits, _):
            guard bits > 0, bits <= 8, 32 % bits == 0 else {
                throw EngineError.unsupportedQuantisation("MLX affine at \(bits) bits")
            }
        case .opaque(let name, _, _):
            throw EngineError.unsupportedQuantisation(name)
        }

        // MLX keeps its scales and biases in sibling tensors, so its kernel
        // needs three spans rather than one. Handled before the common path so
        // that path stays a single walk of one mapping.
        if case .mlxAffine(let bits, let groupSize) = scheme {
            let done: Void? = view.withPlaneSpans { scales, biases in
                view.withRawSpan { source in
                    output.withMutableSpan(of: Float.self) { destination in
                        dequantiseMLXAffine(
                            source, scales: scales, biases: biases, into: &destination,
                            bits: bits, groupSize: groupSize, groups: count / groupSize)
                    }
                }
            }
            guard done != nil else {
                throw EngineError.unsupportedQuantisation(
                    "MLX affine tensor \(view.descriptor.name) has no scale or bias plane")
            }
            return
        }

        // One borrow of the whole tensor rather than one per block: the spans
        // carry their own bounds, so every load below is checked without the
        // check being re-derived 256 times per super-block.
        view.withRawSpan { source in
            output.withMutableSpan(of: Float.self) { destination in
                switch scheme {
                case .none(.float16):
                    for index in 0..<count {
                        destination[index] = Float(
                            unsafe source.unsafeLoadUnaligned(
                                fromByteOffset: index * 2, as: Float16.self))
                    }
                case .none(.bfloat16):
                    // bf16 is fp32 with the low mantissa dropped, so widening
                    // is a shift rather than a conversion: no exponent
                    // rebiasing, and every value round-trips exactly.
                    for index in 0..<count {
                        let bits = unsafe source.unsafeLoadUnaligned(
                            fromByteOffset: index * 2, as: UInt16.self)
                        destination[index] = Float(bitPattern: UInt32(UInt16(littleEndian: bits)) << 16)
                    }
                case .q4_0: dequantiseQ4_0(source, into: &destination, blocks: count / 32)
                case .q4_1: dequantiseQ4_1(source, into: &destination, blocks: count / 32)
                case .q5_0: dequantiseQ5_0(source, into: &destination, blocks: count / 32)
                case .q5_1: dequantiseQ5_1(source, into: &destination, blocks: count / 32)
                case .q8_0: dequantiseQ8_0(source, into: &destination, blocks: count / 32)
                case .q3_K: dequantiseQ3_K(source, into: &destination, blocks: count / 256)
                case .q4_K: dequantiseQ4_K(source, into: &destination, blocks: count / 256)
                case .q5_K: dequantiseQ5_K(source, into: &destination, blocks: count / 256)
                case .q6_K: dequantiseQ6_K(source, into: &destination, blocks: count / 256)
                case .iq2_S: dequantiseIQ2_S(source, into: &destination, blocks: count / 256)
                case .iq3_XXS: dequantiseIQ3_XXS(source, into: &destination, blocks: count / 256)
                case .iq3_S: dequantiseIQ3_S(source, into: &destination, blocks: count / 256)
                case .iq4_XS: dequantiseIQ4_XS(source, into: &destination, blocks: count / 256)
                default:
                    // f32: a copy, and the only case where the source and the
                    // destination already agree.
                    for index in 0..<count {
                        destination[index] = unsafe source.unsafeLoadUnaligned(
                            fromByteOffset: index * 4, as: Float.self)
                    }
                }
            }
        }
    }

    /// Reads an fp16 from an arbitrary byte offset.
    ///
    /// `loadUnaligned` rather than a typed pointer because every `ggml` block
    /// puts its scale at an offset that is not a multiple of 2 for at least one
    /// type — `block_q6_K`'s `d` sits at byte 208 of 210, and `block_q4_K`'s
    /// `dmin` at byte 2 — and a typed load at a misaligned address is undefined
    /// behaviour even where the hardware forgives it.
    @inline(__always)
    static func half(_ source: RawSpan, _ offset: Int) -> Float {
        Float(unsafe source.unsafeLoadUnaligned(fromByteOffset: offset, as: Float16.self))
    }

    /// Reads one byte, bounds-checked by the span.
    @inline(__always)
    static func byte(_ source: RawSpan, _ offset: Int) -> UInt8 {
        unsafe source.unsafeLoad(fromByteOffset: offset, as: UInt8.self)
    }

    // MARK: - Legacy 32-weight blocks

    /// `block_q4_0`: `{ half d; uint8 qs[16]; }`, 18 bytes.
    ///
    /// The two nibbles of each byte are *not* adjacent weights: the low nibbles
    /// fill the first sixteen outputs and the high nibbles the next sixteen.
    /// Getting that backwards produces output that is statistically identical
    /// and semantically noise, which is why it is spelled out.
    static func dequantiseQ4_0(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        for block in 0..<blocks {
            let base = block * 18
            let scale = half(source, base)
            let out = block * 32
            for index in 0..<16 {
                let packed = byte(source, base + 2 + index)
                destination[out + index] = Float(Int(packed & 0x0F) - 8) * scale
                destination[out + 16 + index] = Float(Int(packed >> 4) - 8) * scale
            }
        }
    }

    /// `block_q4_1`: `{ half d; half m; uint8 qs[16]; }`, 20 bytes.
    ///
    /// An offset instead of `Q4_0`'s implicit -8, so the representable range is
    /// asymmetric. llama.cpp mixes this into `Q4_0` and `Q4_K` builds for the
    /// token embedding, which is why a loader that only implements the type
    /// named on the tin cannot read its own files.
    static func dequantiseQ4_1(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        for block in 0..<blocks {
            let base = block * 20
            let scale = half(source, base)
            let offset = half(source, base + 2)
            let out = block * 32
            for index in 0..<16 {
                let packed = byte(source, base + 4 + index)
                destination[out + index] = Float(packed & 0x0F) * scale + offset
                destination[out + 16 + index] = Float(packed >> 4) * scale + offset
            }
        }
    }

    /// `block_q5_0`: `{ half d; uint8 qh[4]; uint8 qs[16]; }`, 22 bytes.
    ///
    /// The fifth bit of weight `j` is bit `j` of the 32-bit plane for the first
    /// sixteen weights and bit `j + 16` for the second sixteen — expressed in
    /// `ggml` as a shift by `j + 12` followed by a mask of `0x10`, which is the
    /// same thing four bits pre-shifted. Written out here rather than copied,
    /// because the compressed form is where a reimplementation goes wrong.
    static func dequantiseQ5_0(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        for block in 0..<blocks {
            let base = block * 22
            let scale = half(source, base)
            let plane = unsafe source.unsafeLoadUnaligned(fromByteOffset: base + 2, as: UInt32.self)
            let out = block * 32
            for index in 0..<16 {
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
        for block in 0..<blocks {
            let base = block * 24
            let scale = half(source, base)
            let offset = half(source, base + 2)
            let plane = unsafe source.unsafeLoadUnaligned(fromByteOffset: base + 4, as: UInt32.self)
            let out = block * 32
            for index in 0..<16 {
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
        for block in 0..<blocks {
            let base = block * 34
            let scale = half(source, base)
            let out = block * 32
            for index in 0..<32 {
                let quant = Int8(bitPattern: byte(source, base + 2 + index))
                destination[out + index] = Float(quant) * scale
            }
        }
    }
}
