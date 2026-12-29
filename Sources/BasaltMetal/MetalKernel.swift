import BasaltCore
import Synchronization

enum MetalKernel: String, CaseIterable, Hashable, Sendable {
    case gemvFloat16 = "gemv_f16"
    case gemvBFloat16 = "gemv_bf16"
    case gemvFloat32 = "gemv_f32"
    case gemmFloat16 = "gemm_f16"
    case gemmFloat32 = "gemm_f32"
    case gemmFloat16Weights = "gemm_f16w_f32a"

    case gemmFloat16Narrow = "gemm_f16_narrow"
    case gemmFloat32Narrow = "gemm_f32_narrow"
    case gemmFloat16WeightsFloatStaging = "gemm_f16w_f32s"
    case gemmFloat16WeightsFloatStagingNarrow = "gemm_f16w_f32s_narrow"
    case gemmFloat16WeightsNarrow = "gemm_f16w_f32a_narrow"

    case gemmFloat16WeightsExact = "gemm_f16w_f32a_exact"

    case gemmFloat16Activation = "gemm_f16w_f16a"
    case gemmFloat16ActivationNarrow = "gemm_f16w_f16a_narrow"
    case gemmFloat16ActivationExact = "gemm_f16w_f16a_exact"

    case gemmFloat16WeightsGated = "gemm_f16w_f32a_gated"
    case gemmFloat16WeightsNarrowGated = "gemm_f16w_f32a_narrow_gated"
    case gemmFloat16WeightsExactGated = "gemm_f16w_f32a_exact_gated"
    case gemmFloat16ActivationGated = "gemm_f16w_f16a_gated"
    case gemmFloat16ActivationNarrowGated = "gemm_f16w_f16a_narrow_gated"
    case gemmFloat16ActivationExactGated = "gemm_f16w_f16a_exact_gated"
    case gemmBFloat16WeightsFloatStaging = "gemm_bf16w_f32s"
    case gemmBFloat16WeightsFloatStagingNarrow = "gemm_bf16w_f32s_narrow"
    case gemmBFloat16Weights = "gemm_bf16w_f32a"
    case gemmBFloat16WeightsNarrow = "gemm_bf16w_f32a_narrow"
    case gemmBFloat16WeightsExact = "gemm_bf16w_f32a_exact"
    case gemmBFloat16Activation = "gemm_bf16w_f16a"
    case gemmBFloat16ActivationNarrow = "gemm_bf16w_f16a_narrow"
    case gemmBFloat16ActivationExact = "gemm_bf16w_f16a_exact"
    case gemmBFloat16WeightsGated = "gemm_bf16w_f32a_gated"
    case gemmBFloat16WeightsNarrowGated = "gemm_bf16w_f32a_narrow_gated"
    case gemmBFloat16WeightsExactGated = "gemm_bf16w_f32a_exact_gated"
    case gemmBFloat16ActivationGated = "gemm_bf16w_f16a_gated"
    case gemmBFloat16ActivationNarrowGated = "gemm_bf16w_f16a_narrow_gated"
    case gemmBFloat16ActivationExactGated = "gemm_bf16w_f16a_exact_gated"
    case gemmQ4_KFloat32 = "gemm_q4_K_f32a"
    case gemmQ4_KFloat16 = "gemm_q4_K_f16a"
    case gemmQ4_KFloat32Gated = "gemm_q4_K_f32a_gated"
    case gemmQ4_KFloat16Gated = "gemm_q4_K_f16a_gated"
    case gemmQ5_KFloat32 = "gemm_q5_K_f32a"
    case gemmQ5_KFloat16 = "gemm_q5_K_f16a"
    case gemmQ5_KFloat32Gated = "gemm_q5_K_f32a_gated"
    case gemmQ5_KFloat16Gated = "gemm_q5_K_f16a_gated"
    case gemmQ5_KFloat32Tall = "gemm_q5_K_f32a_tall"
    case gemmQ5_KFloat16Tall = "gemm_q5_K_f16a_tall"
    case gemmQ5_KFloat32GatedTall = "gemm_q5_K_f32a_gated_tall"
    case gemmQ5_KFloat16GatedTall = "gemm_q5_K_f16a_gated_tall"
    case gemmQ6_KFloat32 = "gemm_q6_K_f32a"
    case gemmQ6_KFloat16 = "gemm_q6_K_f16a"
    case gemmQ6_KFloat32Gated = "gemm_q6_K_f32a_gated"
    case gemmQ6_KFloat16Gated = "gemm_q6_K_f16a_gated"
    case gemmQ4_KFloat32Tall = "gemm_q4_K_f32a_tall"
    case gemmQ4_KFloat16Tall = "gemm_q4_K_f16a_tall"
    case gemmQ4_KFloat32GatedTall = "gemm_q4_K_f32a_gated_tall"
    case gemmQ4_KFloat16GatedTall = "gemm_q4_K_f16a_gated_tall"
    case gemmQ6_KFloat32Tall = "gemm_q6_K_f32a_tall"
    case gemmQ6_KFloat16Tall = "gemm_q6_K_f16a_tall"
    case gemmQ6_KFloat32GatedTall = "gemm_q6_K_f32a_gated_tall"
    case gemmQ6_KFloat16GatedTall = "gemm_q6_K_f16a_gated_tall"
    case gemmQ8_0Float32 = "gemm_q8_0_f32a"
    case gemmQ8_0Float16 = "gemm_q8_0_f16a"
    case gemmQ8_0Float32Gated = "gemm_q8_0_f32a_gated"
    case gemmQ8_0Float16Gated = "gemm_q8_0_f16a_gated"
    case gemmQ4_0Float32 = "gemm_q4_0_f32a"
    case gemmQ4_0Float16 = "gemm_q4_0_f16a"
    case gemmQ4_0Float32Gated = "gemm_q4_0_f32a_gated"
    case gemmQ4_0Float16Gated = "gemm_q4_0_f16a_gated"
    case gemmMXFP4Float32 = "gemm_mxfp4_f32a"
    case gemmMXFP4Float16 = "gemm_mxfp4_f16a"
    case gemmMXFP4Float32Gated = "gemm_mxfp4_f32a_gated"
    case gemmMXFP4Float16Gated = "gemm_mxfp4_f16a_gated"
    case gemmNVFP4Float32 = "gemm_nvfp4_f32a"
    case gemmNVFP4Float16 = "gemm_nvfp4_f16a"
    case gemmNVFP4Float32Gated = "gemm_nvfp4_f32a_gated"
    case gemmNVFP4Float16Gated = "gemm_nvfp4_f16a_gated"
    case gemmTQ1_0Float32 = "gemm_tq1_0_f32a"
    case gemmTQ1_0Float16 = "gemm_tq1_0_f16a"
    case gemmTQ1_0Float32Gated = "gemm_tq1_0_f32a_gated"
    case gemmTQ1_0Float16Gated = "gemm_tq1_0_f16a_gated"
    case gemmTQ2_0Float32 = "gemm_tq2_0_f32a"
    case gemmTQ2_0Float16 = "gemm_tq2_0_f16a"
    case gemmTQ2_0Float32Gated = "gemm_tq2_0_f32a_gated"
    case gemmTQ2_0Float16Gated = "gemm_tq2_0_f16a_gated"

    case gemmFloat32Gated = "gemm_f32_gated"
    case gemmFloat32NarrowGated = "gemm_f32_narrow_gated"

    case gemvQ4_0 = "gemv_q4_0"
    case gemvQ4_0Block = "gemv_q4_0_blk"
    case gemvQ4_1 = "gemv_q4_1"
    case gemvQ5_0 = "gemv_q5_0"
    case gemvQ5_1 = "gemv_q5_1"
    case gemvQ8_0 = "gemv_q8_0"
    case gemvQ8_0Block = "gemv_q8_0_blk"
    case gemvQ2_K = "gemv_q2_K"
    case gemvQ3_K = "gemv_q3_K"
    case gemvQ4_K = "gemv_q4_K"
    /// The super-block decomposition; what a q4_K projection actually dispatches.
    case gemvQ4_KBlock = "gemv_q4_K_blk"
    case gemvQ5_K = "gemv_q5_K"
    /// The super-block decomposition; what a q5_K projection actually dispatches.
    case gemvQ5_KBlock = "gemv_q5_K_blk"
    case gemvQ6_K = "gemv_q6_K"
    /// The super-block decomposition; what a q6_K projection actually dispatches.
    case gemvQ6_KBlock = "gemv_q6_K_blk"
    case gemvIQ4_NL = "gemv_iq4_NL"
    case gemvIQ4_XS = "gemv_iq4_XS"
    case gemvMXFP4 = "gemv_mxfp4"
    case gemvNVFP4 = "gemv_nvfp4"
    case gemvTQ1_0 = "gemv_tq1_0"
    case gemvTQ2_0 = "gemv_tq2_0"
    case gemvMLX4 = "gemv_mlx4"
    case gemvMLX8 = "gemv_mlx8"

    case gemvMLX4OneRow = "gemv_mlx4_r1"

    case gemv2Q4_0 = "gemv2_q4_0_blk"
    case gemv2Q8_0 = "gemv2_q8_0_blk"
    case gemv2Q4_K = "gemv2_q4_K"
    case gemv2Q5_K = "gemv2_q5_K"
    case gemv2Q6_K = "gemv2_q6_K"
    case gemv2Q4_KBlock = "gemv2_q4_K_blk"
    case gemv2Q6_KBlock = "gemv2_q6_K_blk"

    case gemvMultiQ8_0 = "skinny_mma_q8_0"
    case gemvMultiQ4_0 = "skinny_mma_q4_0"
    case gemvMultiQ4_K = "skinny_mma_q4_K"
    case gemvMultiQ5_K = "skinny_mma_q5_K"
    case gemvMultiQ6_K = "skinny_mma_q6_K"
    case gemvMultiFloat16 = "skinny_mma_f16"
    case gemvMultiBFloat16 = "skinny_mma_bf16"

    case gemvQ4_0Normalising = "gemv_q4_0_norm"
    case gemvQ4_0BlockNormalising = "gemv_q4_0_blk_norm"
    case gemvQ4_1Normalising = "gemv_q4_1_norm"
    case gemvQ5_0Normalising = "gemv_q5_0_norm"
    case gemvQ5_1Normalising = "gemv_q5_1_norm"
    case gemvQ8_0Normalising = "gemv_q8_0_norm"
    case gemvQ8_0BlockNormalising = "gemv_q8_0_blk_norm"
    case gemvQ2_KNormalising = "gemv_q2_K_norm"
    case gemvQ3_KNormalising = "gemv_q3_K_norm"
    case gemvQ4_KNormalising = "gemv_q4_K_norm"
    case gemvQ4_KBlockNormalising = "gemv_q4_K_blk_norm"
    case gemvQ5_KNormalising = "gemv_q5_K_norm"
    case gemvQ5_KBlockNormalising = "gemv_q5_K_blk_norm"
    case gemvQ6_KNormalising = "gemv_q6_K_norm"
    case gemvQ6_KBlockNormalising = "gemv_q6_K_blk_norm"
    case gemvIQ4_NLNormalising = "gemv_iq4_NL_norm"
    case gemvIQ4_XSNormalising = "gemv_iq4_XS_norm"
    case gemvMXFP4Normalising = "gemv_mxfp4_norm"
    case gemvNVFP4Normalising = "gemv_nvfp4_norm"
    case gemvTQ1_0Normalising = "gemv_tq1_0_norm"
    case gemvTQ2_0Normalising = "gemv_tq2_0_norm"
    case gemvMLX4Normalising = "gemv_mlx4_norm"
    case gemvMLX4OneRowNormalising = "gemv_mlx4_r1_norm"
    case gemvMLX8Normalising = "gemv_mlx8_norm"
    case gemvFloat16Normalising = "gemv_f16_norm"
    case gemvBFloat16Normalising = "gemv_bf16_norm"
    case gemvFloat32Normalising = "gemv_f32_norm"

    case gemvQ4_0Staged = "gemv_q4_0_norm_staged"
    case gemvQ4_1Staged = "gemv_q4_1_norm_staged"
    case gemvQ5_0Staged = "gemv_q5_0_norm_staged"
    case gemvQ5_1Staged = "gemv_q5_1_norm_staged"
    case gemvQ4_KStaged = "gemv_q4_K_norm_staged"
    case gemvQ5_KStaged = "gemv_q5_K_norm_staged"
    case gemvQ6_KStaged = "gemv_q6_K_norm_staged"

    case gemvFloat32SwiGLU = "gemv_f32_swiglu"
    case gemvFloat16SwiGLU = "gemv_f16_swiglu"
    case gemvBFloat16SwiGLU = "gemv_bf16_swiglu"
    case gemvQ8_0BlockSwiGLU = "gemv_q8_0_blk_swiglu"
    case gemvQ4_0BlockSwiGLU = "gemv_q4_0_blk_swiglu"
    case gemvQ4_KBlockSwiGLU = "gemv_q4_K_blk_swiglu"
    case gemvQ5_KBlockSwiGLU = "gemv_q5_K_blk_swiglu"
    case gemvQ6_KBlockSwiGLU = "gemv_q6_K_blk_swiglu"
    case gemvFloat32NormalisingSwiGLU = "gemv_f32_norm_swiglu"
    case gemvFloat16NormalisingSwiGLU = "gemv_f16_norm_swiglu"
    case gemvBFloat16NormalisingSwiGLU = "gemv_bf16_norm_swiglu"
    case gemvQ8_0BlockNormalisingSwiGLU = "gemv_q8_0_blk_norm_swiglu"
    case gemvQ4_0BlockNormalisingSwiGLU = "gemv_q4_0_blk_norm_swiglu"
    case gemvQ4_KBlockNormalisingSwiGLU = "gemv_q4_K_blk_norm_swiglu"
    case gemvQ5_KBlockNormalisingSwiGLU = "gemv_q5_K_blk_norm_swiglu"
    case gemvQ6_KBlockNormalisingSwiGLU = "gemv_q6_K_blk_norm_swiglu"

    case dequantiseQ4_0 = "dequantise_q4_0"
    case dequantiseQ4_1 = "dequantise_q4_1"
    case dequantiseQ5_0 = "dequantise_q5_0"
    case dequantiseQ5_1 = "dequantise_q5_1"
    case dequantiseQ8_0 = "dequantise_q8_0"
    case dequantiseQ2_K = "dequantise_q2_K"
    case dequantiseQ3_K = "dequantise_q3_K"
    case dequantiseQ4_K = "dequantise_q4_K"
    case dequantiseQ5_K = "dequantise_q5_K"
    case dequantiseQ6_K = "dequantise_q6_K"
    case dequantiseIQ4_NL = "dequantise_iq4_NL"
    case dequantiseIQ4_XS = "dequantise_iq4_XS"
    case dequantiseMXFP4 = "dequantise_mxfp4"
    case dequantiseNVFP4 = "dequantise_nvfp4"
    case dequantiseTQ1_0 = "dequantise_tq1_0"
    case dequantiseTQ2_0 = "dequantise_tq2_0"
    case dequantiseMLX4 = "dequantise_mlx4"
    case dequantiseMLX8 = "dequantise_mlx8"

    case dequantiseHalfQ4_0 = "dequantise_half_q4_0"
    case dequantiseHalfQ4_1 = "dequantise_half_q4_1"
    case dequantiseHalfQ5_0 = "dequantise_half_q5_0"
    case dequantiseHalfQ5_1 = "dequantise_half_q5_1"
    case dequantiseHalfQ8_0 = "dequantise_half_q8_0"
    case dequantiseHalfQ2_K = "dequantise_half_q2_K"
    case dequantiseHalfQ3_K = "dequantise_half_q3_K"
    case dequantiseHalfQ4_K = "dequantise_half_q4_K"
    case dequantiseHalfQ5_K = "dequantise_half_q5_K"
    case dequantiseHalfQ6_K = "dequantise_half_q6_K"
    case dequantiseHalfIQ4_NL = "dequantise_half_iq4_NL"
    case dequantiseHalfIQ4_XS = "dequantise_half_iq4_XS"
    case dequantiseHalfMXFP4 = "dequantise_half_mxfp4"
    case dequantiseHalfNVFP4 = "dequantise_half_nvfp4"
    case dequantiseHalfTQ1_0 = "dequantise_half_tq1_0"
    case dequantiseHalfTQ2_0 = "dequantise_half_tq2_0"
    case dequantiseHalfMLX4 = "dequantise_half_mlx4"
    case dequantiseHalfMLX8 = "dequantise_half_mlx8"

    case rmsNorm = "rms_norm"
    case rmsNormResidual = "rms_norm_residual"
    case rmsNormHalf = "rms_norm_half"
    case rmsNormResidualHalf = "rms_norm_residual_half"
    case rmsNormSiluGated = "rms_norm_silu_gated"
    case rmsNormSiluGatedHalf = "rms_norm_silu_gated_half"
    case rmsNormAdd = "rms_norm_add"
    case rope = "rope_apply"
    case partialRope = "rope_partial_apply"
    case convolution = "conv1d_silu"
    case l2Norm = "l2norm_heads"
    case deltaRule = "delta_rule"
    case deltaRuleChunked = "delta_rule_chunked"
    case querySplit = "split_query_gate"
    case elementwise = "elementwise"
    case appendCacheFloat16 = "kv_append_f16"
    case appendCacheFloat32 = "kv_append_f32"
    case appendCacheKIVI4 = "kv_append_kivi4"
    case appendCacheKIVI2 = "kv_append_kivi2"
    case appendCacheTQ4 = "kv_append_tq4"
    case appendCacheTQ2 = "kv_append_tq2"
    case attentionSplitFloat16 = "attention_split2_f16"
    case attentionSplitFloat32 = "attention_split2_f32"
    case attentionSplitKIVI4 = "attention_split_kivi4"
    case attentionSplitKIVI2 = "attention_split_kivi2"
    case attentionFlashKIVI4 = "attention_flash_kivi4"
    case attentionFlashKIVI2 = "attention_flash_kivi2"
    case attentionSplitTQ4 = "attention_split_tq4"
    case attentionSplitTQ2 = "attention_split_tq2"
    case attentionFlashTQ4 = "attention_flash_tq4"
    case attentionFlashTQ2 = "attention_flash_tq2"
    case attentionFusedDecodeFloat16 = "attention_fused_decode_f16"
    case attentionFusedDecodeFloat32 = "attention_fused_decode_f32"
    case attentionFusedDecodeSplitFloat16 = "attention_fused_decode_split_f16"
    case attentionFusedDecodeSplitFloat32 = "attention_fused_decode_split_f32"

    case attentionFlashFloat16 = "attention_flash_f16"
    case attentionFlashFloat32 = "attention_flash_f32"
    case flashDecodeFloat16 = "flash_decode_f16"
    case flashDecodeFloat32 = "flash_decode_f32"
    case flashDecodeCombine = "flash_decode_combine"

    case argmax = "argmax_f32"
    case gatherQ4_0 = "gather_q4_0"
    case gatherQ4_1 = "gather_q4_1"
    case gatherQ5_0 = "gather_q5_0"
    case gatherQ5_1 = "gather_q5_1"
    case gatherQ8_0 = "gather_q8_0"
    case gatherQ2_K = "gather_q2_K"
    case gatherQ3_K = "gather_q3_K"
    case gatherQ4_K = "gather_q4_K"
    case gatherQ5_K = "gather_q5_K"
    case gatherQ6_K = "gather_q6_K"
    case gatherIQ4_NL = "gather_iq4_NL"
    case gatherIQ4_XS = "gather_iq4_XS"
    case gatherMXFP4 = "gather_mxfp4"
    case gatherNVFP4 = "gather_nvfp4"
    case gatherTQ1_0 = "gather_tq1_0"
    case gatherTQ2_0 = "gather_tq2_0"
    case gatherMLX4 = "gather_mlx4"
    case gatherMLX8 = "gather_mlx8"
    case gatherFloat32 = "gather_f32"
    case gatherFloat16 = "gather_f16"
    case moeRouteTopK = "moe_route_topk"
    case moeCombine = "moe_combine"
    case gatherMMFloat32 = "gather_mm_f32"
    case gatherMMFloat16 = "gather_mm_f16"
    case gatherMMQ4_0 = "gather_mm_q4_0"
    case gatherMMQ8_0 = "gather_mm_q8_0"
    case gatherMMQ4_K = "gather_mm_q4_K"
    case gatherMMQ5_K = "gather_mm_q5_K"
    case gatherMMQ6_K = "gather_mm_q6_K"
}

extension MetalKernel {
    /// Load-bearing: 256 = 8 simdgroups * 32 for GEMV/rms_norm/split reduction; 128 = 4 simdgroups for tiled GEMMs;
    /// 64 = 2 simdgroups for skinny multi-position MMA (`SkinnyGEMV.metal`, `BM = 8, BN = 16`).
    var threadsPerThreadgroup: Int {
        switch self {
            case .moeRouteTopK: 32
            case .gemvMultiQ8_0, .gemvMultiQ4_0, .gemvMultiQ4_K, .gemvMultiQ5_K, .gemvMultiQ6_K,
                .gemvMultiFloat16, .gemvMultiBFloat16:
                64
            case .gemmFloat16, .gemmFloat32, .gemmFloat16Weights,
                .gemmFloat16Narrow, .gemmFloat32Narrow, .gemmFloat16WeightsNarrow,
                .gemmFloat16WeightsFloatStaging, .gemmFloat16WeightsFloatStagingNarrow,
                .gemmFloat16WeightsExact,
                .gemmFloat16Activation, .gemmFloat16ActivationNarrow,
                .gemmFloat16ActivationExact,
                .gemmFloat16WeightsGated, .gemmFloat16WeightsNarrowGated,
                .gemmFloat16WeightsExactGated,
                .gemmFloat16ActivationGated, .gemmFloat16ActivationNarrowGated,
                .gemmFloat16ActivationExactGated,
                .gemmBFloat16WeightsFloatStaging, .gemmBFloat16WeightsFloatStagingNarrow,
                .gemmBFloat16Weights, .gemmBFloat16WeightsNarrow, .gemmBFloat16WeightsExact,
                .gemmBFloat16Activation, .gemmBFloat16ActivationNarrow,
                .gemmBFloat16ActivationExact,
                .gemmBFloat16WeightsGated, .gemmBFloat16WeightsNarrowGated,
                .gemmBFloat16WeightsExactGated,
                .gemmBFloat16ActivationGated, .gemmBFloat16ActivationNarrowGated,
                .gemmBFloat16ActivationExactGated,
                .gemmFloat32Gated, .gemmFloat32NarrowGated,
                .gemmQ4_KFloat32, .gemmQ4_KFloat16, .gemmQ4_KFloat32Gated, .gemmQ4_KFloat16Gated,
                .gemmQ5_KFloat32, .gemmQ5_KFloat16, .gemmQ5_KFloat32Gated, .gemmQ5_KFloat16Gated,
                .gemmQ6_KFloat32, .gemmQ6_KFloat16, .gemmQ6_KFloat32Gated, .gemmQ6_KFloat16Gated,
                .gemmQ8_0Float32, .gemmQ8_0Float16, .gemmQ8_0Float32Gated, .gemmQ8_0Float16Gated,
                .gemmQ4_0Float32, .gemmQ4_0Float16, .gemmQ4_0Float32Gated, .gemmQ4_0Float16Gated,
                .gemmMXFP4Float32, .gemmMXFP4Float16, .gemmMXFP4Float32Gated, .gemmMXFP4Float16Gated,
                .gemmNVFP4Float32, .gemmNVFP4Float16, .gemmNVFP4Float32Gated, .gemmNVFP4Float16Gated,
                .gemmTQ1_0Float32, .gemmTQ1_0Float16, .gemmTQ1_0Float32Gated, .gemmTQ1_0Float16Gated,
                .gemmTQ2_0Float32, .gemmTQ2_0Float16, .gemmTQ2_0Float32Gated, .gemmTQ2_0Float16Gated,
                .deltaRuleChunked, .gatherMMFloat32, .gatherMMFloat16, .gatherMMQ4_0,
                .gatherMMQ8_0, .gatherMMQ4_K, .gatherMMQ5_K, .gatherMMQ6_K:
                128
            case .attentionFlashFloat16, .attentionFlashFloat32, .flashDecodeCombine:
                FlashAttentionLayout.simdgroups * 32
            default: 256
        }
    }

    /// Flash/split kernels need a compile-time head-dimension function constant; an unresolved constant fails pipeline creation, so these are skipped at probe time.
    var specialisesOnHeadDimension: Bool {
        switch self {
            case .attentionFlashFloat16, .attentionFlashFloat32,
                .attentionSplitFloat16, .attentionSplitFloat32,
                .attentionSplitKIVI4, .attentionSplitKIVI2,
                .attentionFlashKIVI4, .attentionFlashKIVI2,
                .attentionSplitTQ4, .attentionSplitTQ2,
                .attentionFlashTQ4, .attentionFlashTQ2,
                .attentionFusedDecodeFloat16, .attentionFusedDecodeFloat32,
                .attentionFusedDecodeSplitFloat16, .attentionFusedDecodeSplitFloat32,
                .flashDecodeFloat16, .flashDecodeFloat32:
                true
            default: false
        }
    }

    /// One namespace per library: Flash.metal=0, Attention.metal=1, AttentionKIVI.metal=2, FlashDecode.metal=3, FusedDecode=4, AttentionTurboQuant.metal=5.
    var headDimensionConstantIndex: Int {
        switch self {
            case .attentionSplitFloat16, .attentionSplitFloat32: 1
            case .attentionSplitKIVI4, .attentionSplitKIVI2,
                .attentionFlashKIVI4, .attentionFlashKIVI2:
                2
            case .flashDecodeFloat16, .flashDecodeFloat32,
                .attentionFusedDecodeSplitFloat16, .attentionFusedDecodeSplitFloat32:
                3
            case .attentionFusedDecodeFloat16, .attentionFusedDecodeFloat32: 4
            case .attentionSplitTQ4, .attentionSplitTQ2,
                .attentionFlashTQ4, .attentionFlashTQ2:
                5
            default: 0
        }
    }

    /// Index 6 (residual) is declared by every GEMV kernel whether or not a residual fold exists — an unbound declared buffer fails Metal's validation layer.
    static let gemvPlaceholderBufferIndices = [6]

    var rowsPerThreadgroup: Int {
        switch self {
            case .gemvMultiQ8_0, .gemvMultiQ4_0, .gemvMultiQ4_K, .gemvMultiQ5_K, .gemvMultiQ6_K,
                .gemvMultiFloat16, .gemvMultiBFloat16:
                16
            default:
                Self.rowsPerThreadgroup * rowsPerSimdgroup
        }
    }

    /// Must agree with MLX4_ROWS_PER_SIMDGROUP / MLX8_ROWS_PER_SIMDGROUP and
    /// with `GEMV_Q4K_BLOCK_BODY`'s hard-coded pair in Quantised.metal.
    var rowsPerSimdgroup: Int {
        switch self {
            case .gemvMLX4, .gemvMLX4Normalising,
                .gemvQ4_0Block, .gemvQ4_0BlockNormalising, .gemv2Q4_0,
                .gemvQ8_0Block, .gemvQ8_0BlockNormalising, .gemv2Q8_0:
                4
            case .gemvQ4_KBlock, .gemvQ4_KBlockNormalising, .gemvQ5_KBlock, .gemvQ5_KBlockNormalising:
                2
            // Output rows: each is a gate row and an up row, so a four-slot body yields two.
            case .gemvQ8_0BlockSwiGLU, .gemvQ8_0BlockNormalisingSwiGLU,
                .gemvQ4_0BlockSwiGLU, .gemvQ4_0BlockNormalisingSwiGLU:
                2
            default: 1
        }
    }

    /// Task-local so both A/B arms (rows-per-simdgroup 1 vs 4) can be built and submitted alternately within one
    /// process, without one arm leaking into a concurrent compile.
    @TaskLocal static var mlxFourBitRowsPerSimdgroup = 1

    static let rowsPerThreadgroup = 8

    /// Whether a prompt chunk's projections read the checkpoint's quantised blocks (`PackedGEMM.metal`) rather than an fp16
    /// copy unpacked at compile time. `nil` decides by memory: packed only when the unpacked copies would not fit the region.
    @TaskLocal static var readsPackedWeights: Bool?

    /// Whether a projection over exactly two positions is a two-position GEMV (`GEMV2_KERNEL`) rather than a tiled GEMM: off by
    /// default, so every region compiled before keeps the kernel it was measured with; a speculative verify pass turns it on.
    @TaskLocal static var projectsTwoPositionsByGEMV = false

    /// Whether a chunk's convolution and delta rule also write the state after the chunk's first token into the cache's
    /// checkpoint, which a speculative verify pass returns to when its second token is rejected. Off by default.
    @TaskLocal static var savesStateAfterFirstToken = false

    /// Minimum chunk width at which `emitDeltaRule` dispatches `delta_rule_chunked` (WY chunkwise `simdgroup_float8x8`,
    /// Yang et al., ICLR 2025) when `keyHeadDimension % 8 == 0` and no first-token checkpoint is requested.
    /// Measured crossover on Apple M3 (`128 × 128`, 16 and 32 heads): `T = 128` is 0.95x, `T = 256` is 1.26x, `T = 512` is 1.44x.
    @TaskLocal static var chunkedDeltaMinimumTokens = 160

    /// The two-position GEMV for `scheme`, or `nil` for a packing that has none.
    static func twoPositionGEMV(for scheme: QuantisationScheme) -> MetalKernel? {
        switch scheme {
            case .q4_0: .gemv2Q4_0
            case .q8_0: .gemv2Q8_0
            // The super-block forms a decode step uses; `q5_K` keeps the per-unit decoder for now.
            case .q4_K: .gemv2Q4_KBlock
            case .q5_K: .gemv2Q5_K
            case .q6_K: .gemv2Q6_KBlock
            default: nil
        }
    }

    /// Multi-position skinny-batch GEMV (`M = 2..8`, single weight read per batch) for speculative
    /// verification and small-batch projections. Returns `nil` if `scheme` has no multi-GEMV kernel or
    /// `inner` doesn't align to the super-block width.
    static func skinnyMultiGEMV(for scheme: QuantisationScheme, inner: Int) -> MetalKernel? {
        switch scheme {
            case .q8_0 where inner % 32 == 0: .gemvMultiQ8_0
            case .q4_0 where inner % 32 == 0: .gemvMultiQ4_0
            case .q4_K where inner % 256 == 0: .gemvMultiQ4_K
            case .q5_K where inner % 256 == 0: .gemvMultiQ5_K
            case .q6_K where inner % 256 == 0: .gemvMultiQ6_K
            case .none(.float16): .gemvMultiFloat16
            case .none(.bfloat16): .gemvMultiBFloat16
            default: nil
        }
    }

    static let skinnyMultiMaxBatch = 8

    /// Whether `node`, a projection against `weights`, compiles to a multi-position skinny GEMV
    /// (`SkinnyGEMV.metal`, `M = 2..8`, single weight read per batch) instead of a padded 64×64 tiled GEMM.
    /// Respects `readsPackedWeights`: when a caller explicitly pins `readsPackedWeights` (e.g., an A/B test
    /// comparing packed vs unpacked tiled GEMM), the tiled GEMM path is preserved.
    static func projectsBySkinnyMultiGEMV(_ node: GraphNode, weights: TensorView) -> Bool {
        guard readsPackedWeights == nil else { return false }
        let shape = node.output.shape
        let columns = shape.leadingDimension
        guard columns > 0, shape.elementCount % columns == 0 else { return false }
        let rows = shape.elementCount / columns
        guard rows >= 2, rows <= skinnyMultiMaxBatch else { return false }
        let inner = weights.shape.leadingDimension
        return skinnyMultiGEMV(for: weights.quantisation, inner: inner) != nil
    }

    /// Whether `node`, a projection against `weights`, compiles to a two-position GEMV under the current knobs.
    static func projectsByTwoPositionGEMV(_ node: GraphNode, weights: TensorView) -> Bool {
        let shape = node.output.shape
        return projectsTwoPositionsByGEMV && shape.elementCount == 2 * shape.leadingDimension
            && twoPositionGEMV(for: weights.quantisation) != nil
    }

    static let tileEdge = 64
}

extension MetalKernel {
    /// Tile height override for packed GEMMs (`nil`: auto — `128` for `q6_K` at multiples of 128 rows where halving
    /// its heavier weight-unpack work wins ~5%, `64` otherwise; `64` or `128` forces one height for A/B tests).
    @TaskLocal static var packedTileRows: Int?

    /// Whether a packed GEMM for `scheme` and `rows` should use the 128-row `_tall` variant.
    static func prefersTallPackedTile(for scheme: QuantisationScheme, rows: Int) -> Bool {
        if let override = packedTileRows { return override == 128 }
        return scheme == .q6_K && rows >= 128 && rows.isMultiple(of: 128)
    }

    /// The packed-weight GEMM for `scheme`, or `nil` for a packing that has none. Named rather than computed: a kernel name
    /// a typo produced would fail at pipeline creation, but one that existed and was the wrong variant would not.
    static func packedGEMM(
        for scheme: QuantisationScheme, narrow: Bool, gated: Bool, tall: Bool = false
    ) -> MetalKernel? {
        let table: [MetalKernel]
        switch scheme {
            case .q4_K:
                table = [
                    .gemmQ4_KFloat32, .gemmQ4_KFloat16, .gemmQ4_KFloat32Gated, .gemmQ4_KFloat16Gated,
                    .gemmQ4_KFloat32Tall, .gemmQ4_KFloat16Tall, .gemmQ4_KFloat32GatedTall,
                    .gemmQ4_KFloat16GatedTall
                ]
            case .q5_K:
                table = [
                    .gemmQ5_KFloat32, .gemmQ5_KFloat16, .gemmQ5_KFloat32Gated, .gemmQ5_KFloat16Gated,
                    .gemmQ5_KFloat32Tall, .gemmQ5_KFloat16Tall, .gemmQ5_KFloat32GatedTall,
                    .gemmQ5_KFloat16GatedTall
                ]
            case .q6_K:
                table = [
                    .gemmQ6_KFloat32, .gemmQ6_KFloat16, .gemmQ6_KFloat32Gated, .gemmQ6_KFloat16Gated,
                    .gemmQ6_KFloat32Tall, .gemmQ6_KFloat16Tall, .gemmQ6_KFloat32GatedTall,
                    .gemmQ6_KFloat16GatedTall
                ]
            case .q8_0:
                table = [
                    .gemmQ8_0Float32, .gemmQ8_0Float16, .gemmQ8_0Float32Gated, .gemmQ8_0Float16Gated,
                    .gemmQ8_0Float32, .gemmQ8_0Float16, .gemmQ8_0Float32Gated, .gemmQ8_0Float16Gated
                ]
            case .q4_0:
                table = [
                    .gemmQ4_0Float32, .gemmQ4_0Float16, .gemmQ4_0Float32Gated, .gemmQ4_0Float16Gated,
                    .gemmQ4_0Float32, .gemmQ4_0Float16, .gemmQ4_0Float32Gated, .gemmQ4_0Float16Gated
                ]
            case .mxfp4:
                table = [
                    .gemmMXFP4Float32, .gemmMXFP4Float16, .gemmMXFP4Float32Gated, .gemmMXFP4Float16Gated,
                    .gemmMXFP4Float32, .gemmMXFP4Float16, .gemmMXFP4Float32Gated, .gemmMXFP4Float16Gated
                ]
            case .nvfp4:
                table = [
                    .gemmNVFP4Float32, .gemmNVFP4Float16, .gemmNVFP4Float32Gated, .gemmNVFP4Float16Gated,
                    .gemmNVFP4Float32, .gemmNVFP4Float16, .gemmNVFP4Float32Gated, .gemmNVFP4Float16Gated
                ]
            case .tq1_0:
                table = [
                    .gemmTQ1_0Float32, .gemmTQ1_0Float16, .gemmTQ1_0Float32Gated, .gemmTQ1_0Float16Gated,
                    .gemmTQ1_0Float32, .gemmTQ1_0Float16, .gemmTQ1_0Float32Gated, .gemmTQ1_0Float16Gated
                ]
            case .tq2_0:
                table = [
                    .gemmTQ2_0Float32, .gemmTQ2_0Float16, .gemmTQ2_0Float32Gated, .gemmTQ2_0Float16Gated,
                    .gemmTQ2_0Float32, .gemmTQ2_0Float16, .gemmTQ2_0Float32Gated, .gemmTQ2_0Float16Gated
                ]
            default: return nil
        }
        return table[(tall ? 4 : 0) + (gated ? 2 : 0) + (narrow ? 1 : 0)]
    }

    /// Positions the packed GEMM `self` covers per threadgroup.
    var packedTileRows: Int { rawValue.hasSuffix("_tall") ? 128 : 64 }
}

/// Which operand-type pair a tiled GEMM multiplies, and at which staging width; staging width is a separate kernel rather than a runtime branch to avoid inflating register pressure.
