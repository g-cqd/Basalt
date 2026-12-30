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

    /// Proved M1–M6 GPU || ANE roofline channel-split share (`A6`, in `0.0 ... 0.75`).
    /// `chipGeneration`: 1..6 (M1..M6); `tier`: 0=Base, 1=Pro, 2=Max, 3=Ultra; `sequenceLength`: token count.
    public static func heteroANEShare(chipGeneration: Int, tier: Int, sequenceLength: Int) -> Float {
        #if canImport(al_bundle)
            let permille = al_basalt_hetero_ane_share_permille(
                Int32(clamping: chipGeneration), Int32(clamping: tier), Int32(clamping: sequenceLength))
            return Float(permille) / 1000.0
        #else
            guard sequenceLength >= 4 else { return 0 }
            if chipGeneration >= 5 { return [0.35, 0.25, 0.18, 0.16][min(max(tier, 0), 3)] }
            if chipGeneration >= 3 { return [0.625, 0.50, 0.35, 0.28][min(max(tier, 0), 3)] }
            return [0.70, 0.625, 0.42, 0.32][min(max(tier, 0), 3)]
        #endif
    }

    /// Proved 3-flight ring slot advance (`A5`, always in `0 ..< flightCount`).
    public static func flightSlotNext(current: Int, flightCount: Int) -> Int {
        #if canImport(al_bundle)
            Int(al_basalt_flight_slot_next(Int32(clamping: current), Int32(clamping: flightCount)))
        #else
            guard flightCount > 0 else { return 0 }
            return (current + 1) % flightCount
        #endif
    }

    /// Proved advisory ANE Neural Conductor safety envelope (`A8`, `0` when confidence < 50%).
    public static func conductorAdvisoryBudget(
        requested: Int, maxBudget: Int, confidencePermille: Int
    ) -> Int {
        #if canImport(al_bundle)
            Int(
                al_basalt_conductor_advisory_budget(
                    Int32(clamping: requested), Int32(clamping: maxBudget),
                    Int32(clamping: confidencePermille)))
        #else
            guard confidencePermille >= 500, requested > 0, maxBudget > 0 else { return 0 }
            return min(requested, maxBudget)
        #endif
    }

    /// Proved `0.4 us` CPU-L1 Neural Reflex adaptive speculation bandit (`U4`, clamped to `minK...maxK`).
    public static func neuralReflexStep(
        currentK: Int, accepted: Int, drafted: Int, minK: Int = 0, maxK: Int = 8
    ) -> Int {
        #if canImport(al_bundle)
            Int(
                al_basalt_neural_reflex_step(
                    Int32(clamping: currentK), Int32(clamping: accepted), Int32(clamping: drafted),
                    Int32(clamping: minK), Int32(clamping: maxK)))
        #else
            guard drafted > 0 else { return min(max(currentK, minK), maxK) }
            if accepted * 4 >= drafted * 3 {
                let step = (accepted == drafted && currentK + 2 <= maxK) ? 2 : 1
                return min(currentK + step, maxK)
            }
            if accepted == 0 { return max(currentK / 2, minK) }
            if accepted * 2 < drafted { return max(currentK - 1, minK) }
            return currentK
        #endif
    }

    /// Proved per-layer SWA ring capacity (`U5`).
    public static func swaLayerCapacity(isLocal: Bool, fullCapacity: Int, slidingWindow: Int) -> Int {
        #if canImport(al_bundle)
            Int(
                al_basalt_swa_layer_capacity(
                    isLocal ? 1 : 0, Int32(clamping: fullCapacity), Int32(clamping: slidingWindow)))
        #else
            guard isLocal, slidingWindow > 0 else { return fullCapacity }
            return min(fullCapacity, slidingWindow)
        #endif
    }

    /// Zero-copy verified Sinkhorn-Knopp Birkhoff doubly-stochastic projection (`U6`, `1 <= size <= 16`).
    public static func mhcSinkhornProject(_ logits: [Float], size: Int, iterations: Int = 20) -> [Float]? {
        #if canImport(al_bundle)
            guard size > 0, size <= 16, iterations >= 1, iterations <= 64, logits.count == size * size else {
                return nil
            }
            var out = [Float](repeating: 0, count: size * size)
            var outLen = 0
            let rc: Int32 = logits.withUnsafeBufferPointer { lBuf in
                out.withUnsafeMutableBufferPointer { oBuf in
                    unsafe al_basalt_mhc_sinkhorn_f32(
                        lBuf.baseAddress, lBuf.count,
                        oBuf.baseAddress, oBuf.count, &outLen,
                        size, Int32(iterations))
                }
            }
            return rc == 1 ? out : nil
        #else
            return nil
        #endif
    }
}
