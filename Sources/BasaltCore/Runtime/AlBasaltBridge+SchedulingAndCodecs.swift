#if canImport(al_bundle)
    internal import al_bundle
#endif

/// Phase 2 & Phase 3 zero-copy `CAlBasalt` extensions: M1–M6 GPU||ANE roofline, 3-flight handoff,
/// Neural Conductor safety envelope, `0.4 us` Neural Reflex bandit, SWA layer capacity, `mHC` Sinkhorn-Knopp,
/// `Paired-VQ16` / `QTIP-256st` ultra-low-bit decoders, and Tensor-Parallel shard partitioner.
extension AlBasaltBridge {
    /// Proved M1–M6 GPU || ANE roofline channel-split share (`A6`, in `0.0 ... 0.75`).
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

    /// Zero-copy verified 16-entry Paired-Codebook VQ (`2.0 bpw`, `42` bytes -> `32` `Float`s per block).
    @discardableResult
    public static func dequantPairedVQ16(_ raw: [UInt8], blocks: Int, into output: inout [Float]) -> Bool {
        #if canImport(al_bundle)
            guard blocks > 0, raw.count >= blocks * 42, output.count >= blocks * 32 else { return false }
            var outLen = 0
            let rc: Int32 = raw.withUnsafeBufferPointer { sBuf in
                output.withUnsafeMutableBufferPointer { oBuf in
                    unsafe al_basalt_dequant_paired_vq16_f32(
                        sBuf.baseAddress, sBuf.count,
                        oBuf.baseAddress, oBuf.count, &outLen, blocks)
                }
            }
            return rc == 1
        #else
            return false
        #endif
    }

    /// Zero-copy verified `QTIP-256st` bitshift-trellis 2-bit decoder (`68` bytes -> `256` `Float`s per block).
    @discardableResult
    public static func dequantQTIP256(_ raw: [UInt8], blocks: Int, into output: inout [Float]) -> Bool {
        #if canImport(al_bundle)
            guard blocks > 0, raw.count >= blocks * 68, output.count >= blocks * 256 else { return false }
            var outLen = 0
            let rc: Int32 = raw.withUnsafeBufferPointer { sBuf in
                output.withUnsafeMutableBufferPointer { oBuf in
                    unsafe al_basalt_dequant_qtip_256st_f32(
                        sBuf.baseAddress, sBuf.count,
                        oBuf.baseAddress, oBuf.count, &outLen, blocks)
                }
            }
            return rc == 1
        #else
            return false
        #endif
    }

    /// Proved Tensor-Parallel row-shard range `start ..< end` for `rank` in `0 ..< worldSize`.
    public static func tpShardRange(
        totalRows: Int, rank: Int, worldSize: Int, alignment: Int = 32
    ) -> Range<Int> {
        guard totalRows > 0, worldSize > 0, rank >= 0, rank < worldSize, alignment > 0 else {
            return 0 ..< 0
        }
        #if canImport(al_bundle)
            let start = Int(
                al_basalt_tp_shard_start(
                    Int32(clamping: totalRows), Int32(clamping: rank),
                    Int32(clamping: worldSize), Int32(clamping: alignment)))
            let end = Int(
                al_basalt_tp_shard_start(
                    Int32(clamping: totalRows), Int32(clamping: rank + 1),
                    Int32(clamping: worldSize), Int32(clamping: alignment)))
            return start ..< Swift.max(start, end)
        #else
            let units = totalRows / alignment
            let start = rank == 0 ? 0 : Swift.min(totalRows, ((units * rank) / worldSize) * alignment)
            let end =
                (rank + 1) == worldSize
                ? totalRows : Swift.min(totalRows, ((units * (rank + 1)) / worldSize) * alignment)
            return start ..< Swift.max(start, end)
        #endif
    }

    /// Proved GGUF v2/v3 header validator (`U2`): checks `"GGUF"` magic, version `2..=3`, and bounded counts.
    public static func validateGGUFHeader(_ bytes: [UInt8]) -> Bool {
        #if canImport(al_bundle)
            guard bytes.count >= 24 else { return false }
            let rc: Int32 = bytes.withUnsafeBufferPointer { buf in
                unsafe al_basalt_gguf_validate_header(buf.baseAddress, buf.count)
            }
            return rc == 1
        #else
            guard bytes.count >= 24,
                bytes[0] == 0x47, bytes[1] == 0x47, bytes[2] == 0x55, bytes[3] == 0x46
            else { return false }
            let ver = UInt32(bytes[4]) | (UInt32(bytes[5]) << 8) | (UInt32(bytes[6]) << 16) | (UInt32(bytes[7]) << 24)
            return ver == 2 || ver == 3
        #endif
    }

    /// Zero-copy verified `Q4_0` block dequantizer (`18` bytes -> `32` `Float`s per block).
    @discardableResult
    public static func dequantQ4Zero(_ raw: [UInt8], blocks: Int, into output: inout [Float]) -> Bool {
        #if canImport(al_bundle)
            guard blocks > 0, raw.count >= blocks * 18, output.count >= blocks * 32 else { return false }
            var outLen = 0
            let rc: Int32 = raw.withUnsafeBufferPointer { sBuf in
                output.withUnsafeMutableBufferPointer { oBuf in
                    unsafe al_basalt_dequant_q4_0_f32(
                        sBuf.baseAddress, sBuf.count,
                        oBuf.baseAddress, oBuf.count, &outLen, blocks)
                }
            }
            return rc == 1
        #else
            return false
        #endif
    }

    /// Zero-copy verified `Q8_0` block dequantizer (`34` bytes -> `32` `Float`s per block).
    @discardableResult
    public static func dequantQ8Zero(_ raw: [UInt8], blocks: Int, into output: inout [Float]) -> Bool {
        #if canImport(al_bundle)
            guard blocks > 0, raw.count >= blocks * 34, output.count >= blocks * 32 else { return false }
            var outLen = 0
            let rc: Int32 = raw.withUnsafeBufferPointer { sBuf in
                output.withUnsafeMutableBufferPointer { oBuf in
                    unsafe al_basalt_dequant_q8_0_f32(
                        sBuf.baseAddress, sBuf.count,
                        oBuf.baseAddress, oBuf.count, &outLen, blocks)
                }
            }
            return rc == 1
        #else
            return false
        #endif
    }

    /// Zero-copy verified `Q4_K` super-block dequantizer (`144` bytes -> `256` `Float`s per block).
    @discardableResult
    public static func dequantQ4K(_ raw: [UInt8], blocks: Int, into output: inout [Float]) -> Bool {
        #if canImport(al_bundle)
            guard blocks > 0, raw.count >= blocks * 144, output.count >= blocks * 256 else { return false }
            var outLen = 0
            let rc: Int32 = raw.withUnsafeBufferPointer { sBuf in
                output.withUnsafeMutableBufferPointer { oBuf in
                    unsafe al_basalt_dequant_q4_k_f32(
                        sBuf.baseAddress, sBuf.count,
                        oBuf.baseAddress, oBuf.count, &outLen, blocks)
                }
            }
            return rc == 1
        #else
            return false
        #endif
    }

    /// Zero-copy verified `Q6_K` super-block dequantizer (`210` bytes -> `256` `Float`s per block).
    @discardableResult
    public static func dequantQ6K(_ raw: [UInt8], blocks: Int, into output: inout [Float]) -> Bool {
        #if canImport(al_bundle)
            guard blocks > 0, raw.count >= blocks * 210, output.count >= blocks * 256 else { return false }
            var outLen = 0
            let rc: Int32 = raw.withUnsafeBufferPointer { sBuf in
                output.withUnsafeMutableBufferPointer { oBuf in
                    unsafe al_basalt_dequant_q6_k_f32(
                        sBuf.baseAddress, sBuf.count,
                        oBuf.baseAddress, oBuf.count, &outLen, blocks)
                }
            }
            return rc == 1
        #else
            return false
        #endif
    }

    /// Zero-copy verified in-place Fast Walsh-Hadamard Transform (`1 <= count <= 4096`, power of two).
    @discardableResult
    public static func fwhtInPlace(_ data: inout [Float]) -> Bool {
        #if canImport(al_bundle)
            let n = data.count
            guard n > 0, n <= 4096, (n & (n - 1)) == 0 else { return false }
            var outLen = 0
            let rc: Int32 = data.withUnsafeMutableBufferPointer { buf in
                unsafe al_basalt_fwht_inplace_f32(buf.baseAddress, buf.count, &outLen, n)
            }
            return rc == 1
        #else
            return false
        #endif
    }

    /// Zero-copy verified Castagnoli CRC32C (`AlAccel.crc32c`, RFC 3720).
    public static func crc32c(_ bytes: [UInt8], seed: UInt32 = 0) -> UInt32? {
        #if canImport(al_bundle)
            return bytes.withUnsafeBufferPointer { buf in
                unsafe al_basalt_crc32c(buf.baseAddress, buf.count, seed)
            }
        #else
            return nil
        #endif
    }

    /// Zero-copy verified constant-time BLAKE3 32-byte digest (`al.std.crypto.blake3`).
    public static func blake3Hash(_ bytes: [UInt8]) -> [UInt8]? {
        #if canImport(al_bundle)
            var out = [UInt8](repeating: 0, count: 32)
            var outLen = 0
            let rc: Int32 = bytes.withUnsafeBufferPointer { inBuf in
                out.withUnsafeMutableBufferPointer { outBuf in
                    unsafe al_basalt_blake3_hash(
                        inBuf.baseAddress, inBuf.count,
                        outBuf.baseAddress, outBuf.count, &outLen)
                }
            }
            return rc == 1 ? out : nil
        #else
            return nil
        #endif
    }

    /// Runtime-detected canonical `al` ISA cluster ID (`AlAccel.detectedCluster()`, 128-bit `hw.optional.arm.caps`):
    /// `0=scalar, 1=arm64Base, 2=arm64V82, 3=arm64V86(M2/M3 I8MM+BF16), 4=arm64Sme2(M4-M6), 5..8=x64, 9..10=rv64, 11=wasm`.
    public static func detectedISACluster() -> Int {
        #if canImport(al_bundle)
            Int(al_basalt_detected_isa_cluster())
        #else
            0
        #endif
    }
}
