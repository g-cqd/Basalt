#if canImport(al_bundle)
    internal import al_bundle
#endif

/// Phase 2 & Phase 3 zero-copy `CAlBasalt` extensions: M1–M6 GPU||ANE roofline, 3-flight handoff,
/// Neural Conductor safety envelope, `0.4 us` Neural Reflex bandit, SWA layer capacity, `mHC` Sinkhorn-Knopp,
/// `Paired-VQ16` / `QTIP-256st` ultra-low-bit decoders, and Tensor-Parallel shard partitioner.
extension AlBasaltBridge {
    /// Proved M1–M6 GPU || ANE roofline channel-split share (`A6`, in `0.0 ... 0.75`).
    /// Fails closed (`0.0`) when any argument exceeds `Int32` range.
    public static func heteroANEShare(chipGeneration: Int, tier: Int, sequenceLength: Int) -> Float {
        guard let gen = Int32(exactly: chipGeneration),
            let t = Int32(exactly: tier),
            let seq = Int32(exactly: sequenceLength)
        else { return 0 }
        #if canImport(al_bundle)
            let permille = al_basalt_hetero_ane_share_permille(gen, t, seq)
            return Float(permille) / 1000.0
        #else
            guard seq >= 4 else { return 0 }
            let idx = min(max(Int(t), 0), 3)
            if gen >= 5 { return [0.35, 0.25, 0.18, 0.16][idx] }
            if gen >= 3 { return [0.625, 0.50, 0.35, 0.28][idx] }
            return [0.70, 0.625, 0.42, 0.32][idx]
        #endif
    }

    /// Proved 3-flight ring slot advance (`A5`, always in `0 ..< flightCount`).
    /// Fails closed (`0`) when arguments overflow `Int32` or `flightCount <= 0`.
    public static func flightSlotNext(current: Int, flightCount: Int) -> Int {
        guard let cur = Int32(exactly: current),
            let count = Int32(exactly: flightCount),
            count > 0, cur >= 0
        else { return 0 }
        #if canImport(al_bundle)
            return Int(al_basalt_flight_slot_next(cur, count))
        #else
            return (Int(cur) + 1) % Int(count)
        #endif
    }

    /// Proved advisory ANE Neural Conductor safety envelope (`A8`, `0` when confidence < 50% or out of `Int32` range).
    public static func conductorAdvisoryBudget(
        requested: Int, maxBudget: Int, confidencePermille: Int
    ) -> Int {
        guard let req = Int32(exactly: requested),
            let cap = Int32(exactly: maxBudget),
            let conf = Int32(exactly: confidencePermille)
        else { return 0 }
        #if canImport(al_bundle)
            return Int(al_basalt_conductor_advisory_budget(req, cap, conf))
        #else
            guard conf >= 500, req > 0, cap > 0 else { return 0 }
            return Int(min(req, cap))
        #endif
    }

    /// Proved `0.4 us` CPU-L1 Neural Reflex adaptive speculation bandit (`U4`, clamped to `minK...maxK`).
    /// Fails closed (`0`) when any parameter overflows `Int32`.
    public static func neuralReflexStep(
        currentK: Int, accepted: Int, drafted: Int, minK: Int = 0, maxK: Int = 8
    ) -> Int {
        guard let cur = Int32(exactly: currentK),
            let acc = Int32(exactly: accepted),
            let drf = Int32(exactly: drafted),
            let lo = Int32(exactly: minK),
            let hi = Int32(exactly: maxK),
            lo >= 0, hi >= lo
        else { return 0 }
        #if canImport(al_bundle)
            return Int(al_basalt_neural_reflex_step(cur, acc, drf, lo, hi))
        #else
            guard drf > 0 else { return Int(min(max(cur, lo), hi)) }
            if Int64(acc) * 4 >= Int64(drf) * 3 {
                let step: Int32 = (acc == drf && cur + 2 <= hi) ? 2 : 1
                return Int(min(cur + step, hi))
            }
            if acc == 0 { return Int(max(cur / 2, lo)) }
            if Int64(acc) * 2 < Int64(drf) { return Int(max(cur - 1, lo)) }
            return Int(cur)
        #endif
    }

    /// Proved per-layer SWA ring capacity (`U5`). Fails closed (`0`) on `Int32` overflow or non-positive capacity.
    public static func swaLayerCapacity(isLocal: Bool, fullCapacity: Int, slidingWindow: Int) -> Int {
        guard let full = Int32(exactly: fullCapacity),
            let win = Int32(exactly: slidingWindow),
            full > 0, win >= 0
        else { return 0 }
        #if canImport(al_bundle)
            return Int(al_basalt_swa_layer_capacity(isLocal ? 1 : 0, full, win))
        #else
            guard isLocal, win > 0 else { return Int(full) }
            return Int(min(full, win))
        #endif
    }

    /// Zero-copy verified Sinkhorn-Knopp Birkhoff doubly-stochastic projection (`U6`, `1 <= size <= 16`).
    public static func mhcSinkhornProject(_ logits: [Float], size: Int, iterations: Int = 20) -> [Float]? {
        #if canImport(al_bundle)
            guard size > 0, size <= 16, iterations >= 1, iterations <= 64,
                let iter32 = Int32(exactly: iterations),
                let expected = checkedByteCount(size, stride: size),
                logits.count == expected
            else { return nil }
            var out = [Float](repeating: 0, count: expected)
            var outLen = 0
            let rc: Int32 = logits.withUnsafeBufferPointer { lBuf in
                out.withUnsafeMutableBufferPointer { oBuf in
                    // SAFETY: `lBuf` and `oBuf` are distinct buffers of exact length `size * size`.
                    unsafe al_basalt_mhc_sinkhorn_f32(
                        lBuf.baseAddress, expected,
                        oBuf.baseAddress, expected, &outLen,
                        size, iter32)
                }
            }
            return (rc == 1 && outLen == expected) ? out : nil
        #else
            return nil
        #endif
    }

    /// Zero-copy verified 16-entry Paired-Codebook VQ (`2.0 bpw`, `42` bytes -> `32` `Float`s per block).
    @discardableResult
    public static func dequantPairedVQ16(_ raw: [UInt8], blocks: Int, into output: inout [Float]) -> Bool {
        #if canImport(al_bundle)
            guard let inBytes = checkedByteCount(blocks, stride: 42),
                let expected = checkedByteCount(blocks, stride: 32),
                raw.count >= inBytes, output.count >= expected
            else { return false }
            var outLen = 0
            let rc: Int32 = raw.withUnsafeBufferPointer { sBuf in
                output.withUnsafeMutableBufferPointer { oBuf in
                    // SAFETY: `sBuf` (`>= inBytes`) and `oBuf` (`>= expected`) are disjoint Array buffers alive
                    // for this synchronous call; `al` writes `expected` floats and records `outLen`.
                    unsafe al_basalt_dequant_paired_vq16_f32(
                        sBuf.baseAddress, inBytes,
                        oBuf.baseAddress, expected, &outLen, blocks)
                }
            }
            return rc == 1 && outLen == expected
        #else
            return false
        #endif
    }

    /// Zero-copy verified `QTIP-256st` bitshift-trellis 2-bit decoder (`68` bytes -> `256` `Float`s per block).
    @discardableResult
    public static func dequantQTIP256(_ raw: [UInt8], blocks: Int, into output: inout [Float]) -> Bool {
        #if canImport(al_bundle)
            guard let inBytes = checkedByteCount(blocks, stride: 68),
                let expected = checkedByteCount(blocks, stride: 256),
                raw.count >= inBytes, output.count >= expected
            else { return false }
            var outLen = 0
            let rc: Int32 = raw.withUnsafeBufferPointer { sBuf in
                output.withUnsafeMutableBufferPointer { oBuf in
                    // SAFETY: `sBuf` (`>= inBytes`) and `oBuf` (`>= expected`) are disjoint Array buffers alive
                    // for this synchronous call; `al` writes `expected` floats and records `outLen`.
                    unsafe al_basalt_dequant_qtip_256st_f32(
                        sBuf.baseAddress, inBytes,
                        oBuf.baseAddress, expected, &outLen, blocks)
                }
            }
            return rc == 1 && outLen == expected
        #else
            return false
        #endif
    }

    /// Proved Tensor-Parallel row-shard range `start ..< end` for `rank` in `0 ..< worldSize`.
    /// Fails closed (`0 ..< 0`) when any parameter overflows `Int32` or is invalid.
    public static func tpShardRange(
        totalRows: Int, rank: Int, worldSize: Int, alignment: Int = 32
    ) -> Range<Int> {
        guard let rows = Int32(exactly: totalRows),
            let rk = Int32(exactly: rank),
            let rkNext = Int32(exactly: rank + 1),
            let ws = Int32(exactly: worldSize),
            let align = Int32(exactly: alignment),
            rows > 0, ws > 0, rk >= 0, rk < ws, align > 0
        else { return 0 ..< 0 }
        #if canImport(al_bundle)
            let start = Int(al_basalt_tp_shard_start(rows, rk, ws, align))
            let end = Int(al_basalt_tp_shard_start(rows, rkNext, ws, align))
            return start ..< Swift.max(start, end)
        #else
            let units = Int(rows) / Int(align)
            let start = rk == 0 ? 0 : Swift.min(Int(rows), ((units * Int(rk)) / Int(ws)) * Int(align))
            let end =
                rkNext == ws
                ? Int(rows) : Swift.min(Int(rows), ((units * Int(rkNext)) / Int(ws)) * Int(align))
            return start ..< Swift.max(start, end)
        #endif
    }

    /// Proved GGUF v2/v3 header validator (`U2`): checks `"GGUF"` magic, version `2..=3`, and bounded counts.
    public static func validateGGUFHeader(_ bytes: [UInt8]) -> Bool {
        #if canImport(al_bundle)
            guard bytes.count >= 24 else { return false }
            let rc: Int32 = bytes.withUnsafeBufferPointer { buf in
                // SAFETY: `buf.baseAddress` is valid for `buf.count` bytes (`>= 24`) for this call.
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
            guard let inBytes = checkedByteCount(blocks, stride: 18),
                let expected = checkedByteCount(blocks, stride: 32),
                raw.count >= inBytes, output.count >= expected
            else { return false }
            var outLen = 0
            let rc: Int32 = raw.withUnsafeBufferPointer { sBuf in
                output.withUnsafeMutableBufferPointer { oBuf in
                    // SAFETY: `sBuf` (`>= inBytes`) and `oBuf` (`>= expected`) are disjoint Array buffers.
                    unsafe al_basalt_dequant_q4_0_f32(
                        sBuf.baseAddress, inBytes,
                        oBuf.baseAddress, expected, &outLen, blocks)
                }
            }
            return rc == 1 && outLen == expected
        #else
            return false
        #endif
    }

    /// Zero-copy verified `Q8_0` block dequantizer (`34` bytes -> `32` `Float`s per block).
    @discardableResult
    public static func dequantQ8Zero(_ raw: [UInt8], blocks: Int, into output: inout [Float]) -> Bool {
        #if canImport(al_bundle)
            guard let inBytes = checkedByteCount(blocks, stride: 34),
                let expected = checkedByteCount(blocks, stride: 32),
                raw.count >= inBytes, output.count >= expected
            else { return false }
            var outLen = 0
            let rc: Int32 = raw.withUnsafeBufferPointer { sBuf in
                output.withUnsafeMutableBufferPointer { oBuf in
                    // SAFETY: `sBuf` (`>= inBytes`) and `oBuf` (`>= expected`) are disjoint Array buffers.
                    unsafe al_basalt_dequant_q8_0_f32(
                        sBuf.baseAddress, inBytes,
                        oBuf.baseAddress, expected, &outLen, blocks)
                }
            }
            return rc == 1 && outLen == expected
        #else
            return false
        #endif
    }

    /// Zero-copy verified `Q4_K` super-block dequantizer (`144` bytes -> `256` `Float`s per block).
    @discardableResult
    public static func dequantQ4K(_ raw: [UInt8], blocks: Int, into output: inout [Float]) -> Bool {
        #if canImport(al_bundle)
            guard let inBytes = checkedByteCount(blocks, stride: 144),
                let expected = checkedByteCount(blocks, stride: 256),
                raw.count >= inBytes, output.count >= expected
            else { return false }
            var outLen = 0
            let rc: Int32 = raw.withUnsafeBufferPointer { sBuf in
                output.withUnsafeMutableBufferPointer { oBuf in
                    // SAFETY: `sBuf` (`>= inBytes`) and `oBuf` (`>= expected`) are disjoint Array buffers.
                    unsafe al_basalt_dequant_q4_k_f32(
                        sBuf.baseAddress, inBytes,
                        oBuf.baseAddress, expected, &outLen, blocks)
                }
            }
            return rc == 1 && outLen == expected
        #else
            return false
        #endif
    }

    /// Zero-copy verified `Q6_K` super-block dequantizer (`210` bytes -> `256` `Float`s per block).
    @discardableResult
    public static func dequantQ6K(_ raw: [UInt8], blocks: Int, into output: inout [Float]) -> Bool {
        #if canImport(al_bundle)
            guard let inBytes = checkedByteCount(blocks, stride: 210),
                let expected = checkedByteCount(blocks, stride: 256),
                raw.count >= inBytes, output.count >= expected
            else { return false }
            var outLen = 0
            let rc: Int32 = raw.withUnsafeBufferPointer { sBuf in
                output.withUnsafeMutableBufferPointer { oBuf in
                    // SAFETY: `sBuf` (`>= inBytes`) and `oBuf` (`>= expected`) are disjoint Array buffers.
                    unsafe al_basalt_dequant_q6_k_f32(
                        sBuf.baseAddress, inBytes,
                        oBuf.baseAddress, expected, &outLen, blocks)
                }
            }
            return rc == 1 && outLen == expected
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
                // SAFETY: `buf` is an exclusive mutable Array buffer of power-of-two length `n <= 4096`.
                unsafe al_basalt_fwht_inplace_f32(buf.baseAddress, n, &outLen, n)
            }
            return rc == 1 && outLen == n
        #else
            return false
        #endif
    }

    /// Zero-copy verified Castagnoli CRC32C (`AlAccel.crc32c`, RFC 3720).
    public static func crc32c(_ bytes: [UInt8], seed: UInt32 = 0) -> UInt32? {
        #if canImport(al_bundle)
            return bytes.withUnsafeBufferPointer { buf in
                // SAFETY: `buf.baseAddress` is valid for `buf.count` bytes (may be `nil` iff `count == 0`).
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
                    // SAFETY: `inBuf` and `outBuf` (`32` bytes) are distinct buffers alive for this call.
                    unsafe al_basalt_blake3_hash(
                        inBuf.baseAddress, inBuf.count,
                        outBuf.baseAddress, 32, &outLen)
                }
            }
            return (rc == 1 && outLen == 32) ? out : nil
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
