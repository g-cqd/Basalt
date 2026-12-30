/// Verification & Parity Test Suite for `CAlBasalt` (`basalt.al_bridge`, 46 zero-copy C11 exports).
proven mod basalt_bridge_tests

use basalt_bridge

suite "Basalt Verified al Bridge (46 Zero-Copy Exports: U1..U6, A1..A8, SDOT/SMMLA/FMLAL/BFDOT/TBL4/SHA256/BLAKE3/PMULL)" {
    test "MXFP4, NVFP4, TQ1_0, TQ2_0, ANE guards, Phase 2-3 & Wave P9 hardware intrinsics" {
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

        // Phase 3: Paired-VQ16, QTIP-256st, TP shard, GGUF header, Q4_0, Q8_0
        var vqSrc = Span<u8>(stack: 42)
        var vqOut = Span<f32>(stack: 32)
        vqSrc[0] = 0x00
        vqSrc[1] = 0x3C
        vqSrc[2] = 127
        vqSrc[3] = 129
        vqSrc[4] = 64
        vqSrc[5] = 0
        vqSrc[34] = 0x10
        expect(alBasaltDequantPairedVQ16(vqSrc, &vqOut, blocks: 1) == 1)
        expect(vqOut[0] > 0.99 && vqOut[1] < -0.99 && vqOut[2] > 0.50 && vqOut[3] == 0.0)

        var qtSrc = Span<u8>(stack: 68)
        var qtOut = Span<f32>(stack: 256)
        qtSrc[0] = 0x00
        qtSrc[1] = 0x3C
        qtSrc[2] = 0x34
        qtSrc[3] = 0x12
        qtSrc[4] = 0xE4
        expect(alBasaltDequantQTIP256(qtSrc, &qtOut, blocks: 1) == 1)
        expect(alBasaltTpShardStart(totalRows: 4096, rank: 0, worldSize: 2, alignment: 32) == 0)
        expect(alBasaltTpShardStart(totalRows: 4096, rank: 1, worldSize: 2, alignment: 32) == 2048)
        expect(alBasaltTpShardStart(totalRows: 4096, rank: 2, worldSize: 2, alignment: 32) == 4096)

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
        q4Src[1] = 0x3C
        q4Src[2] = 0xA9
        expect(alBasaltDequantQ4Zero(q4Src, &q4Out, blocks: 1) == 1)
        expect(q4Out[0] == 1.0 && q4Out[16] == 2.0)

        var q8Src = Span<u8>(stack: 34)
        var q8Out = Span<f32>(stack: 32)
        q8Src[0] = 0x00
        q8Src[1] = 0x3C
        q8Src[2] = 5
        q8Src[3] = 251
        expect(alBasaltDequantQ8Zero(q8Src, &q8Out, blocks: 1) == 1)
        expect(q8Out[0] == 5.0 && q8Out[1] == -5.0)

        // Single-proxy CRC32C (RFC 3720 + multi-block PMULL path) & BLAKE3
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

        // Wave P9 hardware intrinsics: SDOT (Q8xQ8 & Q4xQ8), I8MM SMMLA 2x2, FHM FMLAL, BF16 BFDOT, TBL4 LUT64, HW SHA-256
        var q8A = Span<u8>(stack: 34)
        var q8B = Span<u8>(stack: 34)
        q8A[0] = 0x00
        q8A[1] = 0x3C
        q8B[0] = 0x00
        q8B[1] = 0x3C
        for j in 0..32 {
            q8A[2 +% j] = 2
            q8B[2 +% j] = 3
        }
        expect(alBasaltDotQ8ZeroQ8ZeroF32(q8A, q8B, blocks: 1) == 192.0)

        var q4W = Span<u8>(stack: 18)
        q4W[0] = 0x00
        q4W[1] = 0x3C
        for j in 0..16 { q4W[2 +% j] = 0xA9 }
        expect(alBasaltDotQ4ZeroQ8ZeroF32(q4W, q8B, blocks: 1) == 144.0)

        var rA0 = Span<u8>(stack: 19)
        var rA1 = Span<u8>(stack: 19)
        var rB0 = Span<u8>(stack: 19)
        var rB1 = Span<u8>(stack: 19)
        for j in 0..19 {
            rA0[j] = 2
            rA1[j] = 0xFD
            rB0[j] = 4
            rB1[j] = 0xFF
        }
        var smOut = Span<i32>(stack: 4)
        expect(alBasaltGemmI8Smmla2x2(rA0, rA1, rB0, rB1, kCols: 19, &smOut) == 1)
        expect(smOut[0] == 152 && smOut[1] == -38 && smOut[2] == -228 && smOut[3] == 57)

        var f16A = Span<u8>(stack: 20)
        var f16B = Span<u8>(stack: 20)
        for j in 0..10 {
            f16A[j *% 2] = 0x00
            f16A[j *% 2 +% 1] = 0x40
            f16B[j *% 2] = 0x00
            f16B[j *% 2 +% 1] = 0x42
        }
        expect(alBasaltDotF16PackedF32(f16A, f16B, count: 10) == 60.0)

        var bfA = Span<u8>(stack: 20)
        var bfB = Span<u8>(stack: 20)
        for j in 0..10 {
            bfA[j *% 2] = 0x00
            bfA[j *% 2 +% 1] = 0x40
            bfB[j *% 2] = 0x40
            bfB[j *% 2 +% 1] = 0x40
        }
        expect(alBasaltDotBf16PackedF32(bfA, bfB, count: 10) == 60.0)

        var tab64 = Span<u8>(stack: 64)
        for j in 0..64 { tab64[j] = ((j *% 3 +% 5) & 0xFF) as u8 }
        var lIdx = Span<u8>(stack: 19)
        var lOut = Span<u8>(stack: 19)
        for j in 0..18 { lIdx[j] = (j *% 3) as u8 }
        lIdx[18] = 99
        expect(alBasaltLut64(tab64, lIdx, &lOut, count: 19) == 1)
        expect(lOut[0] == 5 && lOut[17] == tab64[51] && lOut[18] == 0)

        var shaOut = Span<u8>(stack: 32)
        expect(alBasaltSha256(b"abc", &shaOut) == 1)
        expect(shaOut[0] == 0xBA && shaOut[1] == 0x78 && shaOut[2] == 0x16 && shaOut[3] == 0xBF)

        // Fail-closed contract checks across boundary/invalid inputs
        expect(alBasaltDequantMXFP4(mxSrc, &mxOut, blocks: 0) == 0)
        expect(alBasaltDequantNVFP4(nvSrc, &nvOut, blocks: 0) == 0)
        expect(alBasaltDequantTQ1Zero(tq2Src, &tq2Out, blocks: 0) == 0)
        expect(alBasaltDequantTQ2Zero(tq2Src, &tq2Out, blocks: 0) == 0)
        expect(alBasaltDequantQ4Zero(q4Src, &q4Out, blocks: 0) == 0)
        expect(alBasaltDequantQ8Zero(q8Src, &q8Out, blocks: 0) == 0)
        expect(alBasaltDequantPairedVQ16(vqSrc, &vqOut, blocks: 0) == 0)
        expect(alBasaltDequantQTIP256(qtSrc, &qtOut, blocks: 0) == 0)
        expect(alBasaltMhcSinkhornF32(skIn, &skOut, size: 0, iterations: 10) == 0)
        expect(alBasaltDotQ8ZeroQ8ZeroF32(q8A, q8B, blocks: 0) == 0.0)
        expect(alBasaltDotQ4ZeroQ8ZeroF32(q4W, q8B, blocks: 0) == 0.0)
        expect(alBasaltDotF16PackedF32(f16A, f16B, count: 0) == 0.0)
        expect(alBasaltDotBf16PackedF32(bfA, bfB, count: 0) == 0.0)
        expect(alBasaltGemmI8Smmla2x2(rA0, rA1, rB0, rB1, kCols: 2_000_000, &smOut) == 0)
        expect(alBasaltSwaLayerCapacity(isLocal: 1, fullCapacity: 2_000_000, slidingWindow: 1024) == 1_048_576)
        expect(alBasaltNeuralReflexStep(currentK: 50, accepted: 1, drafted: 1, minK: 40, maxK: 50) == 0)
        var shortOut = Span<u8>(stack: 16)
        expect(alBasaltBlake3Hash(b"", &shortOut) == 0)
        expect(alBasaltSha256(b"abc", &shortOut) == 0)
        expect(alBasaltLut64(shortOut, lIdx, &lOut, count: 16) == 0)
    }
}
