#if canImport(al_bundle)
    internal import al_bundle
#endif

/// Safe, zero-copy Swift 6 interface to the formally verified `al` (`proven mod basalt.al_bridge`)
/// static XCFramework (`CAlBasalt`, Phase 1 `Swift -> al` migration).
///
/// Every kernel passes borrowed pointers with explicit lengths (`AL_COUNTED_BY`) across C11 with
/// zero heap allocations, zero copies, and machine-checked RUP proofs (`al verify --auto`).
public enum AlBasaltBridge {
    /// Whether the formally verified `al` static library (`al_bundle`) is linked into this build.
    public static var isAvailable: Bool {
        #if canImport(al_bundle)
            true
        #else
            false
        #endif
    }

    /// Zero-copy verified `RMSNorm` (`al_basalt_rms_norm_f32`).
    @discardableResult
    public static func rmsNorm(
        input: [Float], weights: [Float], epsilon: Float = 1e-5, into output: inout [Float]
    ) -> Bool {
        #if canImport(al_bundle)
            guard !input.isEmpty, weights.count >= input.count, output.count >= input.count else { return false }
            var outLen = 0
            let rc: Int32 = input.withUnsafeBufferPointer { xBuf in
                weights.withUnsafeBufferPointer { wBuf in
                    output.withUnsafeMutableBufferPointer { oBuf in
                        unsafe al_basalt_rms_norm_f32(
                            xBuf.baseAddress, xBuf.count,
                            wBuf.baseAddress, wBuf.count,
                            oBuf.baseAddress, oBuf.count, &outLen, epsilon)
                    }
                }
            }
            return rc == 1
        #else
            return false
        #endif
    }

    /// Zero-copy verified fail-closed greedy `argmax` (`-1` on empty or all-`-inf`/`NaN` logits).
    public static func argmaxChecked(_ logits: [Float]) -> Int? {
        #if canImport(al_bundle)
            guard !logits.isEmpty else { return nil }
            let idx = logits.withUnsafeBufferPointer { buf in
                unsafe al_basalt_argmax_checked_f32(buf.baseAddress, buf.count)
            }
            return idx >= 0 ? Int(idx) : nil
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
                        unsafe al_basalt_moe_route_topk(
                            lBuf.baseAddress, lBuf.count, topK,
                            eBuf.baseAddress, eBuf.count, &eLen,
                            wBuf.baseAddress, wBuf.count, &wLen)
                    }
                }
            }
            guard rc == 1 else { return nil }
            return (experts, weights)
        #else
            return nil
        #endif
    }

    /// Zero-copy verified OCP `MXFP4` block dequantizer (`17` bytes -> `32` `Float`s per block).
    @discardableResult
    public static func dequantMXFP4(_ raw: [UInt8], blocks: Int, into output: inout [Float]) -> Bool {
        #if canImport(al_bundle)
            guard blocks > 0, raw.count >= blocks * 17, output.count >= blocks * 32 else { return false }
            var outLen = 0
            let rc: Int32 = raw.withUnsafeBufferPointer { sBuf in
                output.withUnsafeMutableBufferPointer { oBuf in
                    unsafe al_basalt_dequant_mxfp4_f32(
                        sBuf.baseAddress, sBuf.count,
                        oBuf.baseAddress, oBuf.count, &outLen, blocks)
                }
            }
            return rc == 1
        #else
            return false
        #endif
    }

    /// Zero-copy verified `NVFP4` block dequantizer (`36` bytes -> `64` `Float`s per block).
    @discardableResult
    public static func dequantNVFP4(_ raw: [UInt8], blocks: Int, into output: inout [Float]) -> Bool {
        #if canImport(al_bundle)
            guard blocks > 0, raw.count >= blocks * 36, output.count >= blocks * 64 else { return false }
            var outLen = 0
            let rc: Int32 = raw.withUnsafeBufferPointer { sBuf in
                output.withUnsafeMutableBufferPointer { oBuf in
                    unsafe al_basalt_dequant_nvfp4_f32(
                        sBuf.baseAddress, sBuf.count,
                        oBuf.baseAddress, oBuf.count, &outLen, blocks)
                }
            }
            return rc == 1
        #else
            return false
        #endif
    }

    /// Zero-copy verified BitNet `TQ1_0` block dequantizer (`54` bytes -> `256` `Float`s per block).
    @discardableResult
    public static func dequantTQ1Zero(_ raw: [UInt8], blocks: Int, into output: inout [Float]) -> Bool {
        #if canImport(al_bundle)
            guard blocks > 0, raw.count >= blocks * 54, output.count >= blocks * 256 else { return false }
            var outLen = 0
            let rc: Int32 = raw.withUnsafeBufferPointer { sBuf in
                output.withUnsafeMutableBufferPointer { oBuf in
                    unsafe al_basalt_dequant_tq1_0_f32(
                        sBuf.baseAddress, sBuf.count,
                        oBuf.baseAddress, oBuf.count, &outLen, blocks)
                }
            }
            return rc == 1
        #else
            return false
        #endif
    }

    /// Zero-copy verified BitNet `TQ2_0` block dequantizer (`66` bytes -> `256` `Float`s per block).
    @discardableResult
    public static func dequantTQ2Zero(_ raw: [UInt8], blocks: Int, into output: inout [Float]) -> Bool {
        #if canImport(al_bundle)
            guard blocks > 0, raw.count >= blocks * 66, output.count >= blocks * 256 else { return false }
            var outLen = 0
            let rc: Int32 = raw.withUnsafeBufferPointer { sBuf in
                output.withUnsafeMutableBufferPointer { oBuf in
                    unsafe al_basalt_dequant_tq2_0_f32(
                        sBuf.baseAddress, sBuf.count,
                        oBuf.baseAddress, oBuf.count, &outLen, blocks)
                }
            }
            return rc == 1
        #else
            return false
        #endif
    }

    /// Proved ANE minimum sequence length padding (`S >= 4`, preventing M5/macOS 27 `0xe00002c2`).
    public static func anePaddedSeqLen(_ seqLen: Int) -> Int {
        #if canImport(al_bundle)
            Int(al_basalt_ane_padded_seq_len(Int32(clamping: seqLen)))
        #else
            max(4, seqLen)
        #endif
    }

    /// Proved ANE graph constraint validator (`blobCount <= 16`, `seqLen >= 4`, 64B stride, `>= 49,152 B` surface).
    public static func aneValidateGraph(
        blobCount: Int, seqLen: Int, channels: Int, rowStrideBytes: Int, surfaceBytes: Int
    ) -> Bool {
        #if canImport(al_bundle)
            al_basalt_ane_validate_graph(
                Int32(clamping: blobCount), Int32(clamping: seqLen), Int32(clamping: channels),
                Int32(clamping: rowStrideBytes), Int32(clamping: surfaceBytes)) == 1
        #else
            blobCount >= 0 && blobCount <= 16 && seqLen >= 4 && channels >= 1
                && rowStrideBytes >= 64 && (rowStrideBytes & 63) == 0 && surfaceBytes >= 49_152
        #endif
    }

    /// Proved 1 MiB SRAM-cliff ANE projection chunk splitter (`1..=8`).
    public static func aneSplitProjection(weightBytes: Int64) -> Int {
        #if canImport(al_bundle)
            Int(al_basalt_ane_split_projection(weightBytes))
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
            guard !aneOutput.isEmpty, reference.count >= aneOutput.count else { return false }
            let rc: Int32 = aneOutput.withUnsafeBufferPointer { aBuf in
                reference.withUnsafeBufferPointer { rBuf in
                    unsafe al_basalt_ane_canary_l2_ok(
                        aBuf.baseAddress, aBuf.count,
                        rBuf.baseAddress, rBuf.count, maxRelL2)
                }
            }
            return rc == 1
        #else
            return false
        #endif
    }
}
