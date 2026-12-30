#if canImport(al_bundle)
    internal import al_bundle
#endif

/// Safe, zero-copy Swift 6 interface to the formally verified `al` (`proven mod basalt.al_bridge`)
/// static XCFramework (`CAlBasalt`, Phase 1 `Swift -> al` migration).
///
/// Every kernel passes borrowed pointers with explicit lengths (`AL_COUNTED_BY`) across C11 with
/// zero heap allocations, zero copies, strict `Int32(exactly:)` bounds validation (zero silent clamping),
/// exact `outLen` verification, and machine-checked RUP proofs (`al verify --auto`).
public enum AlBasaltBridge {
    /// Whether the formally verified `al` static library (`al_bundle`) is linked into this build.
    public static var isAvailable: Bool {
        #if canImport(al_bundle)
            true
        #else
            false
        #endif
    }

    /// Overflow-safe product `count * stride`, returning `nil` if negative or overflowing `Int`.
    @inline(__always)
    static func checkedByteCount(_ count: Int, stride: Int) -> Int? {
        guard count > 0, stride > 0 else { return nil }
        let (product, overflow) = count.multipliedReportingOverflow(by: stride)
        return overflow ? nil : product
    }

    /// Zero-copy verified `RMSNorm` (`al_basalt_rms_norm_f32`).
    @discardableResult
    public static func rmsNorm(
        input: [Float], weights: [Float], epsilon: Float = 1e-5, into output: inout [Float]
    ) -> Bool {
        #if canImport(al_bundle)
            let expected = input.count
            guard expected > 0, weights.count >= expected, output.count >= expected else { return false }
            var outLen = 0
            let rc: Int32 = input.withUnsafeBufferPointer { xBuf in
                weights.withUnsafeBufferPointer { wBuf in
                    output.withUnsafeMutableBufferPointer { oBuf in
                        // SAFETY: `xBuf`, `wBuf`, and `oBuf` are distinct Swift Array buffers alive for this
                        // synchronous call with verified capacities `>= expected`; `al` writes at most `expected`.
                        unsafe al_basalt_rms_norm_f32(
                            xBuf.baseAddress, expected,
                            wBuf.baseAddress, expected,
                            oBuf.baseAddress, expected, &outLen, epsilon)
                    }
                }
            }
            return rc == 1 && outLen == expected
        #else
            return false
        #endif
    }

    /// Zero-copy verified fail-closed greedy `argmax` (`-1` on empty or all-`-inf`/`NaN` logits).
    public static func argmaxChecked(_ logits: [Float]) -> Int? {
        #if canImport(al_bundle)
            guard !logits.isEmpty else { return nil }
            let idx = logits.withUnsafeBufferPointer { buf in
                // SAFETY: `buf.baseAddress` is valid for `buf.count` `Float` elements for this call.
                unsafe al_basalt_argmax_checked_f32(buf.baseAddress, buf.count)
            }
            guard idx >= 0, idx < Int64(logits.count) else { return nil }
            return Int(idx)
        #else
            return nil
        #endif
    }

    /// Zero-copy verified MoE Top-K router returning `(experts, normalizedWeights)`.
    public static func moeRouteTopK(_ logits: [Float], topK: Int) -> (experts: [UInt32], weights: [Float])? {
        #if canImport(al_bundle)
            guard !logits.isEmpty, topK > 0, topK <= logits.count else { return nil }
            var experts = [UInt32](repeating: 0, count: topK)
            var weights = [Float](repeating: 0, count: topK)
            var eLen = 0
            var wLen = 0
            let rc: Int32 = logits.withUnsafeBufferPointer { lBuf in
                experts.withUnsafeMutableBufferPointer { eBuf in
                    weights.withUnsafeMutableBufferPointer { wBuf in
                        // SAFETY: `lBuf`, `eBuf`, and `wBuf` are distinct buffers with exact lengths `logits.count`
                        // and `topK`; `al` writes `topK` elements into each output buffer and sets `eLen`/`wLen`.
                        unsafe al_basalt_moe_route_topk(
                            lBuf.baseAddress, lBuf.count, topK,
                            eBuf.baseAddress, topK, &eLen,
                            wBuf.baseAddress, topK, &wLen)
                    }
                }
            }
            guard rc == 1, eLen == topK, wLen == topK else { return nil }
            return (experts, weights)
        #else
            return nil
        #endif
    }

    /// Zero-copy verified OCP `MXFP4` block dequantizer (`17` bytes -> `32` `Float`s per block).
    @discardableResult
    public static func dequantMXFP4(_ raw: [UInt8], blocks: Int, into output: inout [Float]) -> Bool {
        #if canImport(al_bundle)
            guard let inBytes = checkedByteCount(blocks, stride: 17),
                let expected = checkedByteCount(blocks, stride: 32),
                raw.count >= inBytes, output.count >= expected
            else { return false }
            var outLen = 0
            let rc: Int32 = raw.withUnsafeBufferPointer { sBuf in
                output.withUnsafeMutableBufferPointer { oBuf in
                    // SAFETY: `sBuf` (`>= inBytes`) and `oBuf` (`>= expected`) are disjoint Array buffers alive
                    // for this synchronous call; `al` reads `inBytes` and writes `expected` floats.
                    unsafe al_basalt_dequant_mxfp4_f32(
                        sBuf.baseAddress, inBytes,
                        oBuf.baseAddress, expected, &outLen, blocks)
                }
            }
            return rc == 1 && outLen == expected
        #else
            return false
        #endif
    }

    /// Zero-copy verified `NVFP4` block dequantizer (`36` bytes -> `64` `Float`s per block).
    @discardableResult
    public static func dequantNVFP4(_ raw: [UInt8], blocks: Int, into output: inout [Float]) -> Bool {
        #if canImport(al_bundle)
            guard let inBytes = checkedByteCount(blocks, stride: 36),
                let expected = checkedByteCount(blocks, stride: 64),
                raw.count >= inBytes, output.count >= expected
            else { return false }
            var outLen = 0
            let rc: Int32 = raw.withUnsafeBufferPointer { sBuf in
                output.withUnsafeMutableBufferPointer { oBuf in
                    // SAFETY: `sBuf` (`>= inBytes`) and `oBuf` (`>= expected`) are disjoint Array buffers alive
                    // for this synchronous call; `al` reads `inBytes` and writes `expected` floats.
                    unsafe al_basalt_dequant_nvfp4_f32(
                        sBuf.baseAddress, inBytes,
                        oBuf.baseAddress, expected, &outLen, blocks)
                }
            }
            return rc == 1 && outLen == expected
        #else
            return false
        #endif
    }

    /// Zero-copy verified BitNet `TQ1_0` block dequantizer (`54` bytes -> `256` `Float`s per block).
    @discardableResult
    public static func dequantTQ1Zero(_ raw: [UInt8], blocks: Int, into output: inout [Float]) -> Bool {
        #if canImport(al_bundle)
            guard let inBytes = checkedByteCount(blocks, stride: 54),
                let expected = checkedByteCount(blocks, stride: 256),
                raw.count >= inBytes, output.count >= expected
            else { return false }
            var outLen = 0
            let rc: Int32 = raw.withUnsafeBufferPointer { sBuf in
                output.withUnsafeMutableBufferPointer { oBuf in
                    // SAFETY: `sBuf` (`>= inBytes`) and `oBuf` (`>= expected`) are disjoint Array buffers alive
                    // for this synchronous call; `al` reads `inBytes` and writes `expected` floats.
                    unsafe al_basalt_dequant_tq1_0_f32(
                        sBuf.baseAddress, inBytes,
                        oBuf.baseAddress, expected, &outLen, blocks)
                }
            }
            return rc == 1 && outLen == expected
        #else
            return false
        #endif
    }

    /// Zero-copy verified BitNet `TQ2_0` block dequantizer (`66` bytes -> `256` `Float`s per block).
    @discardableResult
    public static func dequantTQ2Zero(_ raw: [UInt8], blocks: Int, into output: inout [Float]) -> Bool {
        #if canImport(al_bundle)
            guard let inBytes = checkedByteCount(blocks, stride: 66),
                let expected = checkedByteCount(blocks, stride: 256),
                raw.count >= inBytes, output.count >= expected
            else { return false }
            var outLen = 0
            let rc: Int32 = raw.withUnsafeBufferPointer { sBuf in
                output.withUnsafeMutableBufferPointer { oBuf in
                    // SAFETY: `sBuf` (`>= inBytes`) and `oBuf` (`>= expected`) are disjoint Array buffers alive
                    // for this synchronous call; `al` reads `inBytes` and writes `expected` floats.
                    unsafe al_basalt_dequant_tq2_0_f32(
                        sBuf.baseAddress, inBytes,
                        oBuf.baseAddress, expected, &outLen, blocks)
                }
            }
            return rc == 1 && outLen == expected
        #else
            return false
        #endif
    }

    /// Proved ANE minimum sequence length padding (`S >= 4`, preventing M5/macOS 27 `0xe00002c2`).
    /// Fails closed (`0`) when `seqLen` exceeds `Int32.max` instead of silently clamping.
    public static func anePaddedSeqLen(_ seqLen: Int) -> Int {
        guard let s = Int32(exactly: seqLen) else { return 0 }
        #if canImport(al_bundle)
            return Int(al_basalt_ane_padded_seq_len(s))
        #else
            return max(4, Int(s))
        #endif
    }

    /// Proved ANE graph constraint validator (`blobCount <= 16`, `seqLen >= 4`, 64B stride, `>= 49,152 B` surface).
    /// Fails closed (`false`) when any dimension exceeds `Int32` range.
    public static func aneValidateGraph(
        blobCount: Int, seqLen: Int, channels: Int, rowStrideBytes: Int, surfaceBytes: Int
    ) -> Bool {
        guard let b = Int32(exactly: blobCount),
            let s = Int32(exactly: seqLen),
            let c = Int32(exactly: channels),
            let r = Int32(exactly: rowStrideBytes),
            let surf = Int32(exactly: surfaceBytes)
        else { return false }
        #if canImport(al_bundle)
            return al_basalt_ane_validate_graph(b, s, c, r, surf) == 1
        #else
            return b >= 0 && b <= 16 && s >= 4 && c >= 1
                && r >= 64 && (r & 63) == 0 && surf >= 49_152
        #endif
    }

    /// Proved 1 MiB SRAM-cliff ANE projection chunk splitter (`1..=8`).
    public static func aneSplitProjection(weightBytes: Int64) -> Int {
        guard weightBytes >= 0 else { return 1 }
        #if canImport(al_bundle)
            return Int(al_basalt_ane_split_projection(weightBytes))
        #else
            if weightBytes <= 1_048_576 { return 1 }
            if weightBytes <= 2_097_152 { return 2 }
            if weightBytes <= 4_194_304 { return 4 }
            return 8
        #endif
    }

    /// Proved fail-closed 1-token ANE numerical canary gate (relative L2 check).
    public static func aneCanaryL2Ok(aneOutput: [Float], reference: [Float], maxRelL2: Float) -> Bool {
        #if canImport(al_bundle)
            let count = aneOutput.count
            guard count > 0, reference.count >= count, maxRelL2.isFinite, maxRelL2 >= 0 else { return false }
            let rc: Int32 = aneOutput.withUnsafeBufferPointer { aBuf in
                reference.withUnsafeBufferPointer { rBuf in
                    // SAFETY: `aBuf` and `rBuf` are valid for `count` floats for the duration of this call.
                    unsafe al_basalt_ane_canary_l2_ok(
                        aBuf.baseAddress, count,
                        rBuf.baseAddress, count, maxRelL2)
                }
            }
            return rc == 1
        #else
            return false
        #endif
    }
}
