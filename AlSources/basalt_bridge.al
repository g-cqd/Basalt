/// Formally Verified Zero-Copy C11 `@export` Surface (`CAlBasalt`, `proven mod basalt.al_bridge`, 46/46 proved exports).
proven mod basalt.al_bridge

use al.std.crypto.blake3
use al.std.crypto.sha256
use al.std.intrinsics.accel
use al.std.ml.dequant
use al.std.ml.iquant
use al.std.ml.nn_ops
use basalt.kernels

@export("al_basalt_rms_norm_f32")
pub fun alBasaltRmsNormF32(_ x: Span<f32>, _ w: Span<f32>, _ out: inout Span<f32>, eps: f32) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (x.count == 0 || x.count > 1_048_576 || w.count < x.count || out.count < x.count) ? (result == 0) : true } {
    let n: usize = x.count
    (n == 0 || n > 1_048_576 || w.count < n || out.count < n) ? 0 : (NnOps.rmsNorm(x, w, count: n, eps: eps, unitOffset: false, &out) ? 1 : 0)
}

@export("al_basalt_dot_q4_0_f32")
pub fun alBasaltDotQ4ZeroF32(_ w: Span<u8>, _ x: Span<f32>, blocks: usize) -> f32
spec { effects no_alloc, no_recursion; ensures (blocks == 0 || blocks > 262_144) ? (result == 0.0) : true } {
    (blocks == 0 || blocks > 262_144 || w.count < blocks *% 18 || x.count < blocks *% 32) ? 0.0 : BlockDequant.dotQ4ZeroF32(w, x, blocks: blocks)
}

@export("al_basalt_dot_iq4_xs_f32")
pub fun alBasaltDotIq4XsF32(_ w: Span<u8>, _ x: Span<f32>, blocks: usize) -> f32
spec { effects no_alloc, no_recursion; ensures (blocks == 0 || blocks > 65_536) ? (result == 0.0) : true } {
    (blocks == 0 || blocks > 65_536 || w.count < blocks *% 136 || x.count < blocks *% 256) ? 0.0 : IQuant.dotIq4XsF32(w, x, blocks: blocks)
}

@export("al_basalt_argmax_checked_f32")
pub fun alBasaltArgmaxCheckedF32(_ logits: Span<f32>) -> i64
spec { effects no_alloc, no_recursion; ensures result >= -1 && result < 1_048_576; ensures (logits.count == 0 || logits.count > 1_048_576) ? (result == -1) : true } {
    (logits.count == 0 || logits.count > 1_048_576) ? -1 : BasaltVerifiedKernels.argmaxCheckedF32(logits)
}

@export("al_basalt_moe_route_topk")
pub fun alBasaltMoeRouteTopK(_ logits: Span<f32>, topK: usize, _ outExperts: inout Span<u32>, _ outWeights: inout Span<f32>) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (logits.count == 0 || logits.count > 1024 || topK == 0 || topK > 64) ? (result == 0) : true } {
    (logits.count == 0 || logits.count > 1024 || topK == 0 || topK > 64) ? 0 : BasaltVerifiedKernels.moeRouteTopKExact(logits, topK: topK, &outExperts, &outWeights)
}

@export("al_basalt_dequant_mxfp4_f32")
pub fun alBasaltDequantMXFP4(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (blocks == 0 || blocks > 131_072) ? (result == 0) : true } { (blocks == 0 || blocks > 131_072) ? 0 : BasaltVerifiedKernels.dequantMXFP4(src, &out, blocks: blocks) }

@export("al_basalt_dequant_nvfp4_f32")
pub fun alBasaltDequantNVFP4(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (blocks == 0 || blocks > 65_536) ? (result == 0) : true } { (blocks == 0 || blocks > 65_536) ? 0 : BasaltVerifiedKernels.dequantNVFP4(src, &out, blocks: blocks) }

@export("al_basalt_dequant_tq1_0_f32")
pub fun alBasaltDequantTQ1Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (blocks == 0 || blocks > 16_384) ? (result == 0) : true } { (blocks == 0 || blocks > 16_384) ? 0 : BasaltVerifiedKernels.dequantTQ1Zero(src, &out, blocks: blocks) }

@export("al_basalt_dequant_tq2_0_f32")
pub fun alBasaltDequantTQ2Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (blocks == 0 || blocks > 16_384) ? (result == 0) : true } { (blocks == 0 || blocks > 16_384) ? 0 : BasaltVerifiedKernels.dequantTQ2Zero(src, &out, blocks: blocks) }

@export("al_basalt_ane_padded_seq_len")
pub fun alBasaltAnePaddedSeqLen(seqLen: i32) -> i32
spec { effects no_alloc, no_recursion; ensures result >= 4 && result <= 1_048_576 } { seqLen < 1 || seqLen > 1_048_576 ? 4 : BasaltVerifiedKernels.anePaddedSeqLen(seqLen: seqLen) }

@export("al_basalt_ane_validate_graph")
pub fun alBasaltAneValidateGraph(blobCount: i32, seqLen: i32, channels: i32, rowStrideBytes: i32, surfaceBytes: i32) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (blobCount < 0 || blobCount > 16 || seqLen < 4 || channels < 1 || surfaceBytes < 49_152) ? (result == 0) : true } {
    (blobCount < 0 || seqLen < 0 || channels < 0 || rowStrideBytes < 0 || surfaceBytes < 0) ? 0 : BasaltVerifiedKernels.aneValidateGraph(blobCount: blobCount, seqLen: seqLen, channels: channels, rowStrideBytes: rowStrideBytes, surfaceBytes: surfaceBytes)
}

@export("al_basalt_ane_split_projection")
pub fun alBasaltAneSplitProjection(weightBytes: i64) -> i32
spec { effects no_alloc, no_recursion; ensures result == 1 || result == 2 || result == 4 || result == 8 } { weightBytes < 0 || weightBytes > 1_000_000_000_000 ? 8 : BasaltVerifiedKernels.aneSplitProjection(weightBytes: weightBytes) }

@export("al_basalt_ane_canary_l2_ok")
pub fun alBasaltAneCanaryL2Ok(_ aneOut: Span<f32>, _ refOut: Span<f32>, maxRelL2: f32) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (aneOut.count == 0 || aneOut.count > 1_048_576 || refOut.count < aneOut.count) ? (result == 0) : true } {
    (aneOut.count == 0 || aneOut.count > 1_048_576 || refOut.count < aneOut.count) ? 0 : BasaltVerifiedKernels.aneCanaryL2Ok(aneOut, refOut, maxRelL2: maxRelL2)
}

@export("al_basalt_hetero_ane_share_permille")
pub fun alBasaltHeteroAneSharePermille(chipGen: i32, tier: i32, seqLen: i32) -> i32
spec { effects no_alloc, no_recursion; ensures result >= 0 && result <= 750; ensures (seqLen < 4) ? (result == 0) : true } {
    (chipGen < 1 || chipGen > 10 || tier < 0 || tier > 3 || seqLen < 0) ? 0 : BasaltVerifiedKernels.heteroANESharePermille(chipGen: chipGen, tier: tier, seqLen: seqLen)
}

@export("al_basalt_flight_slot_next")
pub fun alBasaltFlightSlotNext(current: i32, flightCount: i32) -> i32
spec { effects no_alloc, no_recursion; ensures result >= 0 && result < 16 } {
    (flightCount < 1 || flightCount > 16 || current < 0 || current >= flightCount) ? 0 : BasaltVerifiedKernels.flightSlotNext(current: current, flightCount: flightCount)
}

@export("al_basalt_conductor_advisory_budget")
pub fun alBasaltConductorAdvisoryBudget(requested: i32, maxBudget: i32, confidencePermille: i32) -> i32
spec { effects no_alloc, no_recursion; ensures result >= 0 && result <= 4096; ensures (confidencePermille < 500 || requested <= 0) ? (result == 0) : true } {
    (requested < 0 || maxBudget < 1 || maxBudget > 4096 || confidencePermille < 0 || confidencePermille > 1000) ? 0 : BasaltVerifiedKernels.conductorAdvisoryBudget(requested: requested, maxBudget: maxBudget, confidencePermille: confidencePermille)
}

@export("al_basalt_neural_reflex_step")
pub fun alBasaltNeuralReflexStep(currentK: i32, accepted: i32, drafted: i32, minK: i32, maxK: i32) -> i32
spec { effects no_alloc, no_recursion; ensures result >= 0 && result <= 32 } {
    if minK < 0 || minK > 32 || maxK < minK || maxK > 32 || currentK < minK || currentK > maxK { return (minK >= 0 && minK <= 32) ? minK : 0 }
    if drafted < 0 || accepted < 0 || accepted > drafted || drafted > 64 { return currentK }
    BasaltVerifiedKernels.neuralReflexStep(currentK: currentK, accepted: accepted, drafted: drafted, minK: minK, maxK: maxK)
}

@export("al_basalt_swa_layer_capacity")
pub fun alBasaltSwaLayerCapacity(isLocal: i32, fullCapacity: i32, slidingWindow: i32) -> i32
spec { effects no_alloc, no_recursion; ensures result >= 1 && result <= 1_048_576 } {
    if (isLocal != 0 && isLocal != 1) || fullCapacity < 1 || fullCapacity > 1_048_576 || slidingWindow < 0 || slidingWindow > 1_048_576 { return fullCapacity > 1_048_576 ? 1_048_576 : (fullCapacity > 0 ? fullCapacity : 1) }
    BasaltVerifiedKernels.swaLayerCapacity(isLocal: isLocal, fullCapacity: fullCapacity, slidingWindow: slidingWindow)
}

@export("al_basalt_mhc_sinkhorn_f32")
pub fun alBasaltMhcSinkhornF32(_ logits: Span<f32>, _ out: inout Span<f32>, size: usize, iterations: i32) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (size == 0 || size > 16 || iterations < 1 || iterations > 64) ? (result == 0) : true } { (size == 0 || size > 16 || iterations < 1 || iterations > 64) ? 0 : BasaltVerifiedKernels.mhcSinkhornProject(logits, &out, size: size, iterations: iterations) }

@export("al_basalt_dequant_paired_vq16_f32")
pub fun alBasaltDequantPairedVQ16(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (blocks == 0 || blocks > 131_072) ? (result == 0) : true } { (blocks == 0 || blocks > 131_072) ? 0 : BasaltVerifiedKernels.dequantPairedVQ16(src, &out, blocks: blocks) }

@export("al_basalt_dequant_qtip_256st_f32")
pub fun alBasaltDequantQTIP256(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (blocks == 0 || blocks > 16_384) ? (result == 0) : true } { (blocks == 0 || blocks > 16_384) ? 0 : BasaltVerifiedKernels.dequantQTIP256(src, &out, blocks: blocks) }

@export("al_basalt_tp_shard_start")
pub fun alBasaltTpShardStart(totalRows: i32, rank: i32, worldSize: i32, alignment: i32) -> i32
spec { effects no_alloc, no_recursion; ensures result >= 0 && result <= 1_048_576; ensures (rank == 0) ? (result == 0) : true } {
    (totalRows < 0 || totalRows > 1_048_576 || worldSize < 1 || worldSize > 64 || rank < 0 || rank > worldSize || alignment < 1 || alignment > 1024) ? 0 : BasaltVerifiedKernels.tpShardStart(totalRows: totalRows, rank: rank, worldSize: worldSize, alignment: alignment)
}

@export("al_basalt_gguf_validate_header")
pub fun alBasaltGgufValidateHeader(_ header: Span<u8>) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (header.count < 24 || header.count > 1_000_000_000) ? (result == 0) : true } { (header.count < 24 || header.count > 1_000_000_000) ? 0 : BasaltVerifiedKernels.ggufValidateHeader(header) }

@export("al_basalt_dequant_q4_0_f32")
pub fun alBasaltDequantQ4Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (blocks == 0 || blocks > 131_072) ? (result == 0) : true } { (blocks == 0 || blocks > 131_072) ? 0 : BasaltVerifiedKernels.dequantQ4Zero(src, &out, blocks: blocks) }

@export("al_basalt_dequant_q8_0_f32")
pub fun alBasaltDequantQ8Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (blocks == 0 || blocks > 131_072) ? (result == 0) : true } { (blocks == 0 || blocks > 131_072) ? 0 : BasaltVerifiedKernels.dequantQ8Zero(src, &out, blocks: blocks) }

@export("al_basalt_dequant_q4_k_f32")
pub fun alBasaltDequantQ4K(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (blocks == 0 || blocks > 16_384) ? (result == 0) : true } { (blocks == 0 || blocks > 16_384) ? 0 : BasaltVerifiedKernels.dequantQ4K(src, &out, blocks: blocks) }

@export("al_basalt_dequant_q6_k_f32")
pub fun alBasaltDequantQ6K(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (blocks == 0 || blocks > 16_384) ? (result == 0) : true } { (blocks == 0 || blocks > 16_384) ? 0 : BasaltVerifiedKernels.dequantQ6K(src, &out, blocks: blocks) }

@export("al_basalt_dequant_q4_1_f32")
pub fun alBasaltDequantQ4One(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (blocks == 0 || blocks > 131_072) ? (result == 0) : true } { (blocks == 0 || blocks > 131_072) ? 0 : BasaltVerifiedKernels.dequantQ4One(src, &out, blocks: blocks) }

@export("al_basalt_dequant_q5_0_f32")
pub fun alBasaltDequantQ5Zero(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (blocks == 0 || blocks > 131_072) ? (result == 0) : true } { (blocks == 0 || blocks > 131_072) ? 0 : BasaltVerifiedKernels.dequantQ5Zero(src, &out, blocks: blocks) }

@export("al_basalt_dequant_q5_1_f32")
pub fun alBasaltDequantQ5One(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (blocks == 0 || blocks > 131_072) ? (result == 0) : true } { (blocks == 0 || blocks > 131_072) ? 0 : BasaltVerifiedKernels.dequantQ5One(src, &out, blocks: blocks) }

@export("al_basalt_dequant_iq4_nl_f32")
pub fun alBasaltDequantIQ4NL(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (blocks == 0 || blocks > 131_072) ? (result == 0) : true } { (blocks == 0 || blocks > 131_072) ? 0 : BasaltVerifiedKernels.dequantIQ4NL(src, &out, blocks: blocks) }

@export("al_basalt_dequant_iq4_xs_f32")
pub fun alBasaltDequantIQ4XS(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (blocks == 0 || blocks > 16_384) ? (result == 0) : true } { (blocks == 0 || blocks > 16_384) ? 0 : BasaltVerifiedKernels.dequantIQ4XS(src, &out, blocks: blocks) }

@export("al_basalt_dequant_q2_k_f32")
pub fun alBasaltDequantQ2K(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (blocks == 0 || blocks > 16_384) ? (result == 0) : true } { (blocks == 0 || blocks > 16_384) ? 0 : BasaltVerifiedKernels.dequantQ2K(src, &out, blocks: blocks) }

@export("al_basalt_dequant_q3_k_f32")
pub fun alBasaltDequantQ3K(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (blocks == 0 || blocks > 16_384) ? (result == 0) : true } { (blocks == 0 || blocks > 16_384) ? 0 : BasaltVerifiedKernels.dequantQ3K(src, &out, blocks: blocks) }

@export("al_basalt_dequant_q5_k_f32")
pub fun alBasaltDequantQ5K(_ src: Span<u8>, _ out: inout Span<f32>, blocks: usize) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (blocks == 0 || blocks > 16_384) ? (result == 0) : true } { (blocks == 0 || blocks > 16_384) ? 0 : BasaltVerifiedKernels.dequantQ5K(src, &out, blocks: blocks) }

@export("al_basalt_fwht_inplace_f32")
pub fun alBasaltFwhtInPlaceF32(_ data: inout Span<f32>, n: usize) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (n == 0 || n > 4096 || data.count < n) ? (result == 0) : true } { (n == 0 || n > 4096 || data.count < n) ? 0 : BasaltVerifiedKernels.fwhtInPlaceF32(&data, n: n) }

@export("al_basalt_crc32c")
pub fun alBasaltCrc32c(_ data: Span<u8>, seed: u32) -> u32
spec { effects no_alloc, no_recursion; ensures (data.count > 1_000_000_000) ? (result == seed) : true } { (data.count > 1_000_000_000) ? seed : BasaltVerifiedKernels.crc32cPmull(data, seed: seed) }

@export("al_basalt_detected_isa_cluster")
pub fun alBasaltDetectedIsaCluster() -> i32
spec { effects no_alloc, no_recursion; ensures result >= 0 && result <= 255 } { (AlAccel.detectedCluster() as u8) as i32 }

private fun blake3Ok(_ data: Span<u8>, _ out32: inout Span<u8>) -> i32
spec { effects no_alloc, no_recursion; requires data.count <= 1_000_000_000 && out32.count >= 32; ensures result == 1 } {
    Blake3.hash(data, &out32)
    1
}

@export("al_basalt_blake3_hash")
pub fun alBasaltBlake3Hash(_ data: Span<u8>, _ out32: inout Span<u8>) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (data.count > 1_000_000_000 || out32.count < 32) ? (result == 0) : (result == 1) } { (data.count > 1_000_000_000 || out32.count < 32) ? 0 : blake3Ok(data, &out32) }

@export("al_basalt_dot_q8_0_q8_0_f32")
pub fun alBasaltDotQ8ZeroQ8ZeroF32(_ aQ8: Span<u8>, _ bQ8: Span<u8>, blocks: usize) -> f32
spec { effects no_alloc, no_recursion; ensures (blocks == 0 || blocks > 262_144) ? (result == 0.0) : true } { (blocks == 0 || blocks > 262_144) ? 0.0 : BasaltVerifiedKernels.dotQ8ZeroQ8ZeroF32(aQ8, bQ8, blocks: blocks) }

@export("al_basalt_dot_q4_0_q8_0_f32")
pub fun alBasaltDotQ4ZeroQ8ZeroF32(_ wQ4: Span<u8>, _ xQ8: Span<u8>, blocks: usize) -> f32
spec { effects no_alloc, no_recursion; ensures (blocks == 0 || blocks > 262_144) ? (result == 0.0) : true } { (blocks == 0 || blocks > 262_144) ? 0.0 : BasaltVerifiedKernels.dotQ4ZeroQ8ZeroF32(wQ4, xQ8, blocks: blocks) }

@export("al_basalt_gemm_i8_smmla_2x2")
pub fun alBasaltGemmI8Smmla2x2(_ a0: Span<u8>, _ a1: Span<u8>, _ b0: Span<u8>, _ b1: Span<u8>, kCols: usize, _ outC: inout Span<i32>) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (outC.count < 4 || kCols > 1_048_576) ? (result == 0) : true } { (outC.count < 4 || kCols > 1_048_576) ? 0 : BasaltVerifiedKernels.gemmI8Smmla2x2(a0, a1, b0, b1, kCols: kCols, &outC) }

@export("al_basalt_dot_f16_packed_f32")
pub fun alBasaltDotF16PackedF32(_ aBytes: Span<u8>, _ bBytes: Span<u8>, count: usize) -> f32
spec { effects no_alloc, no_recursion; ensures (count == 0 || count > 1_048_576) ? (result == 0.0) : true } { (count == 0 || count > 1_048_576) ? 0.0 : BasaltVerifiedKernels.dotF16PackedF32(aBytes, bBytes, count: count) }

@export("al_basalt_dot_bf16_packed_f32")
pub fun alBasaltDotBf16PackedF32(_ aBytes: Span<u8>, _ bBytes: Span<u8>, count: usize) -> f32
spec { effects no_alloc, no_recursion; ensures (count == 0 || count > 1_048_576) ? (result == 0.0) : true } { (count == 0 || count > 1_048_576) ? 0.0 : BasaltVerifiedKernels.dotBf16PackedF32(aBytes, bBytes, count: count) }

@export("al_basalt_lut64")
pub fun alBasaltLut64(_ table64: Span<u8>, _ indices: Span<u8>, _ out: inout Span<u8>, count: usize) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (table64.count < 64 || count > 16_777_216 || indices.count < count || out.count < count) ? (result == 0) : true } { (table64.count < 64 || count > 16_777_216 || indices.count < count || out.count < count) ? 0 : BasaltVerifiedKernels.lut64(table64, indices, &out, count: count) }

private fun sha256Ok(_ data: Span<u8>, _ out32: inout Span<u8>) -> i32
spec { effects no_alloc, no_recursion; requires data.count <= 1_000_000_000 && out32.count >= 32; ensures result == 1 } {
    SHA256.hash(data, &out32)
    1
}

@export("al_basalt_sha256")
pub fun alBasaltSha256(_ data: Span<u8>, _ out32: inout Span<u8>) -> i32
spec { effects no_alloc, no_recursion; ensures result == 0 || result == 1; ensures (data.count > 1_000_000_000 || out32.count < 32) ? (result == 0) : (result == 1) } { (data.count > 1_000_000_000 || out32.count < 32) ? 0 : sha256Ok(data, &out32) }
