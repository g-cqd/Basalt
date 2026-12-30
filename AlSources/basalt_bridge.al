/// Formally Verified Zero-Copy C11 `@export` Surface (`CAlBasalt`, `proven mod basalt.al_bridge`).
proven mod basalt.al_bridge

use al.std.crypto.blake3
use al.std.intrinsics.accel
use al.std.ml.dequant
use al.std.ml.iquant
use al.std.ml.moe_router
use al.std.ml.nn_ops
use al.std.ml.sampling_spec
use basalt.kernels

// MARK: - Zero-Copy C11 `@export` Surface (`CAlBasalt`)

@export("al_basalt_rms_norm_f32")
pub fun alBasaltRmsNormF32(_ x: Span<f32>, _ w: Span<f32>, _ out: inout Span<f32>, eps: f32) -> i32
spec { effects no_alloc, no_recursion } {
    let n: usize = x.count
    if n == 0 || n > 1_048_576 || w.count < n || out.count < n { return 0 }
    NnOps.rmsNorm(x, w, count: n, eps: eps, unitOffset: false, &out) ? 1 : 0
}

@export("al_basalt_dot_q4_0_f32")
pub fun alBasaltDotQ4ZeroF32(_ w: Span<u8>, _ x: Span<f32>, blocks: usize) -> f32
spec { effects no_alloc, no_recursion } {
    if blocks == 0 || blocks > 262_144 || w.count < blocks *% 18 || x.count < blocks *% 32 { return 0.0 }
    BlockDequant.dotQ4ZeroF32(w, x, blocks: blocks)
}

@export("al_basalt_dot_iq4_xs_f32")
pub fun alBasaltDotIq4XsF32(_ w: Span<u8>, _ x: Span<f32>, blocks: usize) -> f32
spec { effects no_alloc, no_recursion } {
    if blocks == 0 || blocks > 65_536 || w.count < blocks *% 136 || x.count < blocks *% 256 { return 0.0 }
    IQuant.dotIq4XsF32(w, x, blocks: blocks)
}

@export("al_basalt_argmax_checked_f32")
pub fun alBasaltArgmaxCheckedF32(_ logits: Span<f32>) -> i64
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.argmaxCheckedF32(logits)
}

@export("al_basalt_moe_route_topk")
pub fun alBasaltMoeRouteTopK(
    _ logits: Span<f32>,
    topK: usize,
    _ outExperts: inout Span<u32>,
    _ outWeights: inout Span<f32>
) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.moeRouteTopKExact(logits, topK: topK, &outExperts, &outWeights)
}

@export("al_basalt_dequant_mxfp4_f32")
pub fun alBasaltDequantMXFP4(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantMXFP4(src, &out, blocks: blocks)
}

@export("al_basalt_dequant_nvfp4_f32")
pub fun alBasaltDequantNVFP4(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantNVFP4(src, &out, blocks: blocks)
}

@export("al_basalt_dequant_tq1_0_f32")
pub fun alBasaltDequantTQ1Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantTQ1Zero(src, &out, blocks: blocks)
}

@export("al_basalt_dequant_tq2_0_f32")
pub fun alBasaltDequantTQ2Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantTQ2Zero(src, &out, blocks: blocks)
}

@export("al_basalt_ane_padded_seq_len")
pub fun alBasaltAnePaddedSeqLen(seqLen: i32) -> i32
spec { effects no_alloc, no_recursion } {
    if seqLen < 1 || seqLen > 1_048_576 { return 4 }
    BasaltVerifiedKernels.anePaddedSeqLen(seqLen: seqLen)
}

@export("al_basalt_ane_validate_graph")
pub fun alBasaltAneValidateGraph(
    blobCount: i32,
    seqLen: i32,
    channels: i32,
    rowStrideBytes: i32,
    surfaceBytes: i32
) -> i32
spec { effects no_alloc, no_recursion } {
    if blobCount < 0 || seqLen < 0 || channels < 0 || rowStrideBytes < 0 || surfaceBytes < 0 { return 0 }
    BasaltVerifiedKernels.aneValidateGraph(
        blobCount: blobCount, seqLen: seqLen, channels: channels,
        rowStrideBytes: rowStrideBytes, surfaceBytes: surfaceBytes
    )
}

@export("al_basalt_ane_split_projection")
pub fun alBasaltAneSplitProjection(weightBytes: i64) -> i32
spec { effects no_alloc, no_recursion } {
    if weightBytes < 0 || weightBytes > 1_000_000_000_000 { return 8 }
    BasaltVerifiedKernels.aneSplitProjection(weightBytes: weightBytes)
}

@export("al_basalt_ane_canary_l2_ok")
pub fun alBasaltAneCanaryL2Ok(_ aneOut: Span<f32>, _ refOut: Span<f32>, maxRelL2: f32) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.aneCanaryL2Ok(aneOut, refOut, maxRelL2: maxRelL2)
}

@export("al_basalt_hetero_ane_share_permille")
pub fun alBasaltHeteroAneSharePermille(chipGen: i32, tier: i32, seqLen: i32) -> i32
spec { effects no_alloc, no_recursion } {
    if chipGen < 1 || chipGen > 10 || tier < 0 || tier > 3 || seqLen < 0 { return 0 }
    BasaltVerifiedKernels.heteroANESharePermille(chipGen: chipGen, tier: tier, seqLen: seqLen)
}

@export("al_basalt_flight_slot_next")
pub fun alBasaltFlightSlotNext(current: i32, flightCount: i32) -> i32
spec { effects no_alloc, no_recursion } {
    if flightCount < 1 || flightCount > 16 || current < 0 || current >= flightCount { return 0 }
    BasaltVerifiedKernels.flightSlotNext(current: current, flightCount: flightCount)
}

@export("al_basalt_conductor_advisory_budget")
pub fun alBasaltConductorAdvisoryBudget(requested: i32, maxBudget: i32, confidencePermille: i32) -> i32
spec { effects no_alloc, no_recursion } {
    if requested < 0 || maxBudget < 1 || maxBudget > 4096 || confidencePermille < 0 || confidencePermille > 1000 {
        return 0
    }
    BasaltVerifiedKernels.conductorAdvisoryBudget(
        requested: requested, maxBudget: maxBudget, confidencePermille: confidencePermille
    )
}

@export("al_basalt_neural_reflex_step")
pub fun alBasaltNeuralReflexStep(currentK: i32, accepted: i32, drafted: i32, minK: i32, maxK: i32) -> i32
spec { effects no_alloc, no_recursion } {
    if minK < 0 || maxK < minK || maxK > 32 || currentK < minK || currentK > maxK { return minK >= 0 ? minK : 0 }
    if drafted < 0 || accepted < 0 || accepted > drafted || drafted > 64 { return currentK }
    BasaltVerifiedKernels.neuralReflexStep(
        currentK: currentK, accepted: accepted, drafted: drafted, minK: minK, maxK: maxK
    )
}

@export("al_basalt_swa_layer_capacity")
pub fun alBasaltSwaLayerCapacity(isLocal: i32, fullCapacity: i32, slidingWindow: i32) -> i32
spec { effects no_alloc, no_recursion } {
    if (isLocal != 0 && isLocal != 1) || fullCapacity < 1 || fullCapacity > 1_048_576
        || slidingWindow < 0 || slidingWindow > 1_048_576 { return fullCapacity > 0 ? fullCapacity : 1 }
    BasaltVerifiedKernels.swaLayerCapacity(
        isLocal: isLocal, fullCapacity: fullCapacity, slidingWindow: slidingWindow
    )
}

@export("al_basalt_mhc_sinkhorn_f32")
pub fun alBasaltMhcSinkhornF32(_ logits: Span<f32>, _ out: inout Span<f32>, size: usize, iterations: i32) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.mhcSinkhornProject(logits, &out, size: size, iterations: iterations)
}

@export("al_basalt_dequant_paired_vq16_f32")
pub fun alBasaltDequantPairedVQ16(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantPairedVQ16(src, &out, blocks: blocks)
}

@export("al_basalt_dequant_qtip_256st_f32")
pub fun alBasaltDequantQTIP256(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantQTIP256(src, &out, blocks: blocks)
}

@export("al_basalt_tp_shard_start")
pub fun alBasaltTpShardStart(totalRows: i32, rank: i32, worldSize: i32, alignment: i32) -> i32
spec { effects no_alloc, no_recursion } {
    if totalRows < 0 || totalRows > 1_048_576 || worldSize < 1 || worldSize > 64
        || rank < 0 || rank > worldSize || alignment < 1 || alignment > 1024 { return 0 }
    BasaltVerifiedKernels.tpShardStart(
        totalRows: totalRows, rank: rank, worldSize: worldSize, alignment: alignment
    )
}

@export("al_basalt_gguf_validate_header")
pub fun alBasaltGgufValidateHeader(_ header: Span<u8>) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.ggufValidateHeader(header)
}

@export("al_basalt_dequant_q4_0_f32")
pub fun alBasaltDequantQ4Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantQ4Zero(src, &out, blocks: blocks)
}

@export("al_basalt_dequant_q8_0_f32")
pub fun alBasaltDequantQ8Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantQ8Zero(src, &out, blocks: blocks)
}

@export("al_basalt_dequant_q4_k_f32")
pub fun alBasaltDequantQ4K(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantQ4K(src, &out, blocks: blocks)
}

@export("al_basalt_dequant_q6_k_f32")
pub fun alBasaltDequantQ6K(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantQ6K(src, &out, blocks: blocks)
}

@export("al_basalt_dequant_q4_1_f32")
pub fun alBasaltDequantQ4One(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantQ4One(src, &out, blocks: blocks)
}

@export("al_basalt_dequant_q5_0_f32")
pub fun alBasaltDequantQ5Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantQ5Zero(src, &out, blocks: blocks)
}

@export("al_basalt_dequant_q5_1_f32")
pub fun alBasaltDequantQ5One(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantQ5One(src, &out, blocks: blocks)
}

@export("al_basalt_dequant_iq4_nl_f32")
pub fun alBasaltDequantIQ4NL(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantIQ4NL(src, &out, blocks: blocks)
}

@export("al_basalt_dequant_iq4_xs_f32")
pub fun alBasaltDequantIQ4XS(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantIQ4XS(src, &out, blocks: blocks)
}

@export("al_basalt_dequant_q2_k_f32")
pub fun alBasaltDequantQ2K(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantQ2K(src, &out, blocks: blocks)
}

@export("al_basalt_dequant_q3_k_f32")
pub fun alBasaltDequantQ3K(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantQ3K(src, &out, blocks: blocks)
}

@export("al_basalt_dequant_q5_k_f32")
pub fun alBasaltDequantQ5K(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.dequantQ5K(src, &out, blocks: blocks)
}

@export("al_basalt_fwht_inplace_f32")
pub fun alBasaltFwhtInPlaceF32(_ data: inout Span<f32>, n: usize) -> i32
spec { effects no_alloc, no_recursion } {
    BasaltVerifiedKernels.fwhtInPlaceF32(&data, n: n)
}

@export("al_basalt_crc32c")
pub fun alBasaltCrc32c(_ data: Span<u8>, seed: u32) -> u32
spec { effects no_alloc, no_recursion } {
    AlAccel.crc32c(data, seed: seed)
}

@export("al_basalt_detected_isa_cluster")
pub fun alBasaltDetectedIsaCluster() -> i32
spec { effects no_alloc, no_recursion } {
    (AlAccel.detectedCluster() as u8) as i32
}

@export("al_basalt_blake3_hash")
pub fun alBasaltBlake3Hash(_ data: Span<u8>, _ out32: inout Span<u8>) -> i32
spec { effects no_alloc, no_recursion } {
    if out32.count < 32 { return 0 }
    Blake3.hash(data, &out32)
    1
}

suite "Basalt Verified al Bridge (U1/U4/U5/U6 + A1/A3/A5/A6/A7/A8 + Core ML)" {
    test "MXFP4, NVFP4, TQ1_0, TQ2_0 exact decoding and ANE proved invariants" {
        // MXFP4: e=127 -> d=0.5; q[0] = 0x21 (lo=1->1.0*0.5=0.5, hi=2->2.0*0.5=1.0)
        var mxSrc = Span<u8>(stack: 17)
        var mxOut = Span<f32>(stack: 32)
        mxSrc[0] = 127
        mxSrc[1] = 0x21
        expect(alBasaltDequantMXFP4(mxSrc, &mxOut, blocks: 1) == 1)
        expect(mxOut[0] == 0.5 && mxOut[16] == 1.0)

        // NVFP4: sub-block 0 d=0x38 (exp=7, man=0 -> 0.5), q[0]=0x34 (lo=4->2.0, hi=3->1.5)
        var nvSrc = Span<u8>(stack: 36)
        var nvOut = Span<f32>(stack: 64)
        nvSrc[0] = 0x38
        nvSrc[4] = 0x34
        expect(alBasaltDequantNVFP4(nvSrc, &nvOut, blocks: 1) == 1)
        expect(nvOut[0] == 2.0 && nvOut[8] == 1.5)

        // TQ2_0: d=0x3C00 (1.0), qs[0]=0x02 (bits 0..1 = 2 -> 2-1 = +1.0, bits 2..3 = 0 -> -1.0)
        var tq2Src = Span<u8>(stack: 66)
        var tq2Out = Span<f32>(stack: 256)
        tq2Src[0] = 0x02
        tq2Src[64] = 0x00
        tq2Src[65] = 0x3C
        expect(alBasaltDequantTQ2Zero(tq2Src, &tq2Out, blocks: 1) == 1)
        expect(tq2Out[0] == 1.0 && tq2Out[32] == -1.0)

        // ANE guards
        expect(alBasaltAnePaddedSeqLen(seqLen: 1) == 4 && alBasaltAnePaddedSeqLen(seqLen: 64) == 64)
        expect(alBasaltAneValidateGraph(blobCount: 16, seqLen: 4, channels: 64, rowStrideBytes: 128, surfaceBytes: 49_152) == 1)
        expect(alBasaltAneValidateGraph(blobCount: 17, seqLen: 4, channels: 64, rowStrideBytes: 128, surfaceBytes: 49_152) == 0)
        expect(alBasaltAneValidateGraph(blobCount: 4, seqLen: 1, channels: 64, rowStrideBytes: 128, surfaceBytes: 49_152) == 0)
        expect(alBasaltAneSplitProjection(weightBytes: 512_000) == 1)
        expect(alBasaltAneSplitProjection(weightBytes: 2_000_000) == 2)
        expect(alBasaltAneSplitProjection(weightBytes: 4_000_000) == 4)
        expect(alBasaltAneSplitProjection(weightBytes: 16_000_000) == 8)

        // Canary L2 gate
        var refV = Span<f32>(stack: 4)
        var okV = Span<f32>(stack: 4)
        var badV = Span<f32>(stack: 4)
        refV[0] = 1.0
        refV[1] = 2.0
        refV[2] = -1.0
        refV[3] = 4.0
        okV[0] = 1.001
        okV[1] = 1.999
        okV[2] = -1.0
        okV[3] = 4.0
        badV[0] = 5.0
        badV[1] = 2.0
        badV[2] = -1.0
        badV[3] = 4.0
        expect(alBasaltAneCanaryL2Ok(okV, refV, maxRelL2: 0.01) == 1)
        expect(alBasaltAneCanaryL2Ok(badV, refV, maxRelL2: 0.01) == 0)

        // Phase 2 verified kernels (A5/A6/A8/U4/U5/U6)
        expect(alBasaltHeteroAneSharePermille(chipGen: 2, tier: 1, seqLen: 1) == 0)
        expect(alBasaltHeteroAneSharePermille(chipGen: 2, tier: 1, seqLen: 512) == 625)
        expect(alBasaltHeteroAneSharePermille(chipGen: 5, tier: 2, seqLen: 512) == 180)
        expect(alBasaltFlightSlotNext(current: 0, flightCount: 3) == 1)
        expect(alBasaltFlightSlotNext(current: 2, flightCount: 3) == 0)
        expect(alBasaltConductorAdvisoryBudget(requested: 128, maxBudget: 64, confidencePermille: 800) == 64)
        expect(alBasaltConductorAdvisoryBudget(requested: 16, maxBudget: 64, confidencePermille: 400) == 0)
        expect(alBasaltNeuralReflexStep(currentK: 2, accepted: 2, drafted: 2, minK: 0, maxK: 8) == 4)
        expect(alBasaltNeuralReflexStep(currentK: 4, accepted: 0, drafted: 4, minK: 0, maxK: 8) == 2)
        expect(alBasaltSwaLayerCapacity(isLocal: 1, fullCapacity: 8192, slidingWindow: 1024) == 1024)
        expect(alBasaltSwaLayerCapacity(isLocal: 0, fullCapacity: 8192, slidingWindow: 1024) == 8192)

        var skIn = Span<f32>(stack: 4)
        var skOut = Span<f32>(stack: 4)
        skIn[0] = 0.0
        skIn[1] = 0.0
        skIn[2] = 0.0
        skIn[3] = 0.0
        expect(alBasaltMhcSinkhornF32(skIn, &skOut, size: 2, iterations: 10) == 1)
        expect(skOut[0] > 0.49 && skOut[0] < 0.51 && skOut[3] > 0.49 && skOut[3] < 0.51)

        // Phase 3: Paired-VQ16 (42 B -> 32 weights)
        var vqSrc = Span<u8>(stack: 42)
        var vqOut = Span<f32>(stack: 32)
        vqSrc[0] = 0x00
        vqSrc[1] = 0x3C  // fp16 1.0
        vqSrc[2] = 127   // codebook[0].a = +127 -> +1.0
        vqSrc[3] = 129   // codebook[0].b = -127 -> -1.0
        vqSrc[4] = 64    // codebook[1].a = +64
        vqSrc[5] = 0     // codebook[1].b = 0
        vqSrc[34] = 0x10 // pair 0 -> entry 0, pair 1 -> entry 1
        expect(alBasaltDequantPairedVQ16(vqSrc, &vqOut, blocks: 1) == 1)
        expect(vqOut[0] > 0.99 && vqOut[1] < -0.99 && vqOut[2] > 0.50 && vqOut[3] == 0.0)

        // Phase 3: QTIP-256st (68 B -> 256 weights) & TP shard boundaries
        var qtSrc = Span<u8>(stack: 68)
        var qtOut = Span<f32>(stack: 256)
        qtSrc[0] = 0x00
        qtSrc[1] = 0x3C  // fp16 1.0
        qtSrc[2] = 0x34
        qtSrc[3] = 0x12
        qtSrc[4] = 0xE4
        expect(alBasaltDequantQTIP256(qtSrc, &qtOut, blocks: 1) == 1)
        expect(alBasaltTpShardStart(totalRows: 4096, rank: 0, worldSize: 2, alignment: 32) == 0)
        expect(alBasaltTpShardStart(totalRows: 4096, rank: 1, worldSize: 2, alignment: 32) == 2048)
        expect(alBasaltTpShardStart(totalRows: 4096, rank: 2, worldSize: 2, alignment: 32) == 4096)

        // GGUF v3 header validation + Q4_0 & Q8_0 dequant
        var hdr = Span<u8>(stack: 24)
        hdr[0] = 0x47
        hdr[1] = 0x47
        hdr[2] = 0x55
        hdr[3] = 0x46
        hdr[4] = 3
        hdr[8] = 16
        hdr[16] = 8
        expect(alBasaltGgufValidateHeader(hdr) == 1)
        hdr[4] = 9
        expect(alBasaltGgufValidateHeader(hdr) == 0)

        var q4Src = Span<u8>(stack: 18)
        var q4Out = Span<f32>(stack: 32)
        q4Src[0] = 0x00
        q4Src[1] = 0x3C  // fp16 1.0
        q4Src[2] = 0xA9  // lo=9->+1, hi=10->+2
        expect(alBasaltDequantQ4Zero(q4Src, &q4Out, blocks: 1) == 1)
        expect(q4Out[0] == 1.0 && q4Out[16] == 2.0)

        var q8Src = Span<u8>(stack: 34)
        var q8Out = Span<f32>(stack: 32)
        q8Src[0] = 0x00
        q8Src[1] = 0x3C  // fp16 1.0
        q8Src[2] = 5
        q8Src[3] = 251  // -5
        expect(alBasaltDequantQ8Zero(q8Src, &q8Out, blocks: 1) == 1)
        expect(q8Out[0] == 5.0 && q8Out[1] == -5.0)

        // Single-proxy CRC32C (RFC 3720 + multi-block PMULL path) & BLAKE3 (official empty vector af1349b9...)
        expect(alBasaltCrc32c(b"123456789", seed: 0) == 0xE306_9283)
        var crcBuf = Span<u8>(stack: 129)
        for ci in 0..129 { crcBuf[ci] = ((ci *% 37 +% 13) & 0xFF) as u8 }
        var refCrc0: u32 = 0xFFFF_FFFF
        for ci in 0..129 {
            refCrc0 = refCrc0 ^ (crcBuf[ci] as u32)
            for _ in 0..8 { refCrc0 = (refCrc0 >> 1) ^ (0x82F6_3B78 & (0 -% (refCrc0 & 1))) }
        }
        expect(alBasaltCrc32c(crcBuf, seed: 0) == (refCrc0 ^ 0xFFFF_FFFF))
        var b3Out = Span<u8>(stack: 32)
        expect(alBasaltBlake3Hash(b"", &b3Out) == 1)
        expect(b3Out[0] == 0xAF && b3Out[1] == 0x13 && b3Out[2] == 0x49 && b3Out[3] == 0xB9)
    }
}
