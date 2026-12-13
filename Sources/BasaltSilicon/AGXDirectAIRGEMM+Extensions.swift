extension AGXDirectAIRGEMM {
    /// Emits a zero-MSL `64x64` TG-staged FP16->FP32 GEMM with **in-register column bias-add**
    /// (using the hardware-verified AGX3 `simdgroup_float8x8` lane map `col0 = ((lane & 1) << 1) | ((lane & 8) >> 1)`)
    /// followed by an optional in-register `<64 x float>` activation (`none`/`relu`/`silu`/`gelu`)
    /// with zero extra barrier and zero threadgroup round-trip.
    public static func emitBlocked64x64WithBias(
        name: String = "basalt_air_gemm_64x64_bias",
        epilogue: Epilogue = .none,
        platform: Platform = .macOS,
        osVersion: (major: Int, minor: Int) = (27, 2)
    ) -> String {
        var lines: [String] = [
            "@sA = internal addrspace(3) global [2560 x half] undef, align 16",
            "@sB = internal addrspace(3) global [2304 x half] undef, align 16",
            blockedBiasPrologue(name: name)
        ]
        appendZeroInits(into: &lines)
        lines.append(blockedStage())
        appendInnerUnroll(into: &lines)
        appendBlockedBiasStore(epilogue: epilogue, into: &lines)
        lines.append(declsAndAttrs(needsExp: epilogue == .silu || epilogue == .gelu))
        let md = """
            !9 = !{void (half addrspace(1)*, half addrspace(1)*, float addrspace(1)*, float addrspace(1)*, <4 x i32> addrspace(2)*, <2 x i32>, i32, i32, i32)* @\(name), !10, !11}
            !10 = !{}
            !11 = !{!12, !13, !14, !15, !20, !21, !22, !23, !24}
            !12 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"A"}
            !13 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"B"}
            !14 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"bias"}
            !15 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"C"}
            !20 = !{i32 4, !"air.buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 4, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"uint4", !"air.arg_name", !"dims"}
            !21 = !{i32 5, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"tgid"}
            !22 = !{i32 6, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
            !23 = !{i32 7, !"air.simdgroup_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"sgid"}
            !24 = !{i32 8, !"air.thread_index_in_simdgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"lane"}
            """
        return wrapModule(platform: platform, osVersion: osVersion, body: lines.joined(separator: "\n"), kernelMD: md)
    }

    /// Emits a zero-MSL **Group-wise Asymmetric W4A16** (`groupSize` = `32`, `64`, or `128`)
    /// `64x64` TG-staged `4x4` register-blocked direct Apple AIR GEMM (`deq = (half(u4) - zero) * scale`).
    public static func emitGroupwiseW4A16_64x64(
        name: String = "basalt_air_w4a16_64x64",
        groupSize: Int = 32,
        epilogue: Epilogue = .none,
        platform: Platform = .macOS,
        osVersion: (major: Int, minor: Int) = (27, 2)
    ) -> String {
        let gShift: Int =
            switch groupSize {
                case 64: 6
                case 128: 7
                default: 5
            }
        var lines: [String] = [
            "@sA = internal addrspace(3) global [2560 x half] undef, align 16",
            "@sB = internal addrspace(3) global [2304 x half] undef, align 16",
            w4a16Prologue(name: name)
        ]
        appendZeroInits(into: &lines)
        lines.append(w4a16Stage(groupShift: gShift))
        appendInnerUnroll(into: &lines)
        appendBlockedStore(epilogue: epilogue, into: &lines)
        lines.append(declsAndAttrs(needsExp: epilogue == .silu || epilogue == .gelu))
        let md = """
            !9 = !{void (half addrspace(1)*, i8 addrspace(1)*, half addrspace(1)*, half addrspace(1)*, float addrspace(1)*, <4 x i32> addrspace(2)*, <2 x i32>, i32, i32)* @\(name), !10, !11}
            !10 = !{}
            !11 = !{!12, !13, !14, !15, !20, !21, !22, !23, !24}
            !12 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"A"}
            !13 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"B_q4"}
            !14 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"scales"}
            !15 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"zeros"}
            !20 = !{i32 4, !"air.buffer", !"air.location_index", i32 4, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"C"}
            !21 = !{i32 5, !"air.buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 5, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"uint4", !"air.arg_name", !"dims"}
            !22 = !{i32 6, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"tgid"}
            !23 = !{i32 7, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
            !24 = !{i32 8, !"air.simdgroup_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"sgid"}
            """
        return wrapModule(platform: platform, osVersion: osVersion, body: lines.joined(separator: "\n"), kernelMD: md)
    }

    /// Emits a zero-MSL Direct Apple AIR fused online-softmax FlashAttention kernel
    /// (`O = softmax((Q * K^T) * scale) * V`, 32-lane simdgroup per query row, `headDim = 32`).
    public static func emitFlashAttention(
        name: String = "basalt_air_flash_attn",
        causal: Bool = true,
        platform: Platform = .macOS,
        osVersion: (major: Int, minor: Int) = (27, 2)
    ) -> String {
        let body = flashBody(name: name, causal: causal)
        let md = """
            !9 = !{void (float addrspace(1)*, float addrspace(1)*, float addrspace(1)*, float addrspace(1)*, <4 x i32> addrspace(2)*, float addrspace(2)*, i32, i32)* @\(name), !10, !11}
            !10 = !{}
            !11 = !{!12, !13, !14, !15, !20, !21, !22, !23}
            !12 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"Q"}
            !13 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"K"}
            !14 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"V"}
            !15 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"O"}
            !20 = !{i32 4, !"air.buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 4, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"uint4", !"air.arg_name", !"dims"}
            !21 = !{i32 5, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 5, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"scale"}
            !22 = !{i32 6, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tgx"}
            !23 = !{i32 7, !"air.thread_index_in_simdgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"lane"}
            """
        return wrapModule(platform: platform, osVersion: osVersion, body: body, kernelMD: md)
    }

    private static func blockedBiasPrologue(name: String) -> String {
        """
        define void @\(name)(half addrspace(1)* noalias nonnull nocapture noundef readonly "air-buffer-no-alias" %A, half addrspace(1)* noalias nonnull nocapture noundef readonly "air-buffer-no-alias" %B, float addrspace(1)* noalias nonnull nocapture noundef readonly "air-buffer-no-alias" %bias, float addrspace(1)* noalias nonnull nocapture noundef writeonly "air-buffer-no-alias" %C, <4 x i32> addrspace(2)* nocapture noundef readonly align 16 dereferenceable(16) "air-buffer-no-alias" %dims, <2 x i32> noundef %tgid, i32 noundef %tid, i32 noundef %sgid, i32 noundef %lane) local_unnamed_addr #0 {
        entry:
          %d = load <4 x i32>, <4 x i32> addrspace(2)* %dims, align 16
          %N32 = extractelement <4 x i32> %d, i64 1
          %K32 = extractelement <4 x i32> %d, i64 2
          %N = zext i32 %N32 to i64
          %K = zext i32 %K32 to i64
          %tx = extractelement <2 x i32> %tgid, i64 0
          %ty = extractelement <2 x i32> %tgid, i64 1
          %ty64 = zext i32 %ty to i64
          %tgRow64 = shl nuw nsw i64 %ty64, 6
          %tx64 = zext i32 %tx to i64
          %tgCol64 = shl nuw nsw i64 %tx64, 6
          %tid64 = zext i32 %tid to i64
          %aRow0 = lshr i64 %tid64, 2
          %aColC = and i64 %tid64, 3
          %aCol = shl nuw nsw i64 %aColC, 3
          %aRow1 = add nuw nsw i64 %aRow0, 32
          %gARow0 = add nuw nsw i64 %tgRow64, %aRow0
          %gARow1 = add nuw nsw i64 %tgRow64, %aRow1
          %gABase0_r = mul nuw nsw i64 %gARow0, %K
          %gABase0 = add nuw nsw i64 %gABase0_r, %aCol
          %gABase1_r = mul nuw nsw i64 %gARow1, %K
          %gABase1 = add nuw nsw i64 %gABase1_r, %aCol
          %sAOff0_r = mul nuw nsw i64 %aRow0, 40
          %sAOff0 = add nuw nsw i64 %sAOff0_r, %aCol
          %sAOff1 = add nuw nsw i64 %sAOff0, 1280
          %sAPtr0 = getelementptr inbounds [2560 x half], [2560 x half] addrspace(3)* @sA, i64 0, i64 %sAOff0
          %sAPtr1 = getelementptr inbounds [2560 x half], [2560 x half] addrspace(3)* @sA, i64 0, i64 %sAOff1
          %sAVec0 = bitcast half addrspace(3)* %sAPtr0 to <8 x half> addrspace(3)*
          %sAVec1 = bitcast half addrspace(3)* %sAPtr1 to <8 x half> addrspace(3)*
          %bRow0 = lshr i64 %tid64, 3
          %bColC = and i64 %tid64, 7
          %bCol = shl nuw nsw i64 %bColC, 3
          %bRow1 = add nuw nsw i64 %bRow0, 16
          %gBCol = add nuw nsw i64 %tgCol64, %bCol
          %bRow0N = mul nuw nsw i64 %bRow0, %N
          %bRow1N = mul nuw nsw i64 %bRow1, %N
          %gBBase0 = add nuw nsw i64 %bRow0N, %gBCol
          %gBBase1 = add nuw nsw i64 %bRow1N, %gBCol
          %sBOff0_r = mul nuw nsw i64 %bRow0, 72
          %sBOff0 = add nuw nsw i64 %sBOff0_r, %bCol
          %sBOff1 = add nuw nsw i64 %sBOff0, 1152
          %sBPtr0 = getelementptr inbounds [2304 x half], [2304 x half] addrspace(3)* @sB, i64 0, i64 %sBOff0
          %sBPtr1 = getelementptr inbounds [2304 x half], [2304 x half] addrspace(3)* @sB, i64 0, i64 %sBOff1
          %sBVec0 = bitcast half addrspace(3)* %sBPtr0 to <8 x half> addrspace(3)*
          %sBVec1 = bitcast half addrspace(3)* %sBPtr1 to <8 x half> addrspace(3)*
          %sgRowBit = lshr i32 %sgid, 1
          %sgColBit = and i32 %sgid, 1
          %sgRowB64 = zext i32 %sgRowBit to i64
          %sgRow = shl nuw nsw i64 %sgRowB64, 5
          %sgColB64 = zext i32 %sgColBit to i64
          %sgCol = shl nuw nsw i64 %sgColB64, 5
          %sAReadBase = mul nuw nsw i64 %sgRow, 40
        """
    }

    private static func appendBlockedBiasStore(epilogue: Epilogue, into lines: inout [String]) {
        lines.append("store:")
        lines.append("  %cStride0 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %N, i64 1")
        lines.append("  %outRowBase = add nuw nsw i64 %tgRow64, %sgRow")
        lines.append("  %outColBase = add nuw nsw i64 %tgCol64, %sgCol")
        // AGX3 hardware-verified lane-to-column map: col0 = ((lane & 1) << 1) | ((lane & 8) >> 1)
        lines.append("  %lBit0 = and i32 %lane, 1")
        lines.append("  %lBit3 = and i32 %lane, 8")
        lines.append("  %cLo = shl nuw nsw i32 %lBit0, 1")
        lines.append("  %cHi = lshr i32 %lBit3, 1")
        lines.append("  %laneCol0_32 = or i32 %cLo, %cHi")
        lines.append("  %laneCol0 = zext i32 %laneCol0_32 to i64")

        // Preload 4 <64 x float> column bias vectors (one per 8-column tile nj in 0..<4)
        for nj in 0 ..< 4 {
            let bCol = "%bCol_\(nj)"
            lines.append("  %tileCol_\(nj) = add nuw nsw i64 %outColBase, \(nj * 8)")
            lines.append("  \(bCol) = add nuw nsw i64 %tileCol_\(nj), %laneCol0")
            lines.append("  %bPtr_\(nj) = getelementptr inbounds float, float addrspace(1)* %bias, i64 \(bCol)")
            lines.append("  %bVec2P_\(nj) = bitcast float addrspace(1)* %bPtr_\(nj) to <2 x float> addrspace(1)*")
            lines.append("  %bPair_\(nj) = load <2 x float>, <2 x float> addrspace(1)* %bVec2P_\(nj), align 8")
            lines.append("  %bE0_\(nj) = extractelement <2 x float> %bPair_\(nj), i64 0")
            lines.append("  %bE1_\(nj) = extractelement <2 x float> %bPair_\(nj), i64 1")
            lines.append("  %bV0_\(nj) = insertelement <64 x float> zeroinitializer, float %bE0_\(nj), i64 0")
            lines.append("  %bV_\(nj) = insertelement <64 x float> %bV0_\(nj), float %bE1_\(nj), i64 1")
        }

        for mi in 0 ..< 4 {
            lines.append("  %rC_\(mi) = add nuw nsw i64 %outRowBase, \(mi * 8)")
            lines.append("  %rCOff_\(mi) = mul nuw nsw i64 %rC_\(mi), %N")
            for nj in 0 ..< 4 {
                lines.append("  %biased_\(mi)_\(nj) = fadd fast <64 x float> %c\(mi)\(nj)_4, %bV_\(nj)")
                let finalReg = appendInRegEpilogue(
                    epilogue,
                    input: "%biased_\(mi)_\(nj)",
                    tag: "ep\(mi)\(nj)",
                    into: &lines
                )
                lines.append("  %cCol_\(mi)_\(nj) = add nuw nsw i64 %outColBase, \(nj * 8)")
                lines.append("  %cOff_\(mi)_\(nj) = add nuw nsw i64 %rCOff_\(mi), %cCol_\(mi)_\(nj)")
                lines.append(
                    "  %cPtr_\(mi)_\(nj) = getelementptr inbounds float, float addrspace(1)* %C, i64 %cOff_\(mi)_\(nj)")
                lines.append(
                    "  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> \(finalReg), float addrspace(1)* nocapture writeonly %cPtr_\(mi)_\(nj), <2 x i64> <i64 8, i64 8>, <2 x i64> %cStride0, <2 x i64> zeroinitializer) #5"
                )
            }
        }
        lines.append("  ret void\n}")
    }

    private static func w4a16Prologue(name: String) -> String {
        """
        define void @\(name)(half addrspace(1)* noalias nonnull nocapture noundef readonly "air-buffer-no-alias" %A, i8 addrspace(1)* noalias nonnull nocapture noundef readonly "air-buffer-no-alias" %Bq4, half addrspace(1)* noalias nonnull nocapture noundef readonly "air-buffer-no-alias" %scales, half addrspace(1)* noalias nonnull nocapture noundef readonly "air-buffer-no-alias" %zeros, float addrspace(1)* noalias nonnull nocapture noundef writeonly "air-buffer-no-alias" %C, <4 x i32> addrspace(2)* nocapture noundef readonly align 16 dereferenceable(16) "air-buffer-no-alias" %dims, <2 x i32> noundef %tgid, i32 noundef %tid, i32 noundef %sgid) local_unnamed_addr #0 {
        entry:
          %d = load <4 x i32>, <4 x i32> addrspace(2)* %dims, align 16
          %N32 = extractelement <4 x i32> %d, i64 1
          %K32 = extractelement <4 x i32> %d, i64 2
          %N = zext i32 %N32 to i64
          %K = zext i32 %K32 to i64
          %NHalf = lshr i64 %N, 1
          %tx = extractelement <2 x i32> %tgid, i64 0
          %ty = extractelement <2 x i32> %tgid, i64 1
          %ty64 = zext i32 %ty to i64
          %tgRow64 = shl nuw nsw i64 %ty64, 6
          %tx64 = zext i32 %tx to i64
          %tgCol64 = shl nuw nsw i64 %tx64, 6
          %tid64 = zext i32 %tid to i64
          %aRow0 = lshr i64 %tid64, 2
          %aColC = and i64 %tid64, 3
          %aCol = shl nuw nsw i64 %aColC, 3
          %aRow1 = add nuw nsw i64 %aRow0, 32
          %gARow0 = add nuw nsw i64 %tgRow64, %aRow0
          %gARow1 = add nuw nsw i64 %tgRow64, %aRow1
          %gABase0_r = mul nuw nsw i64 %gARow0, %K
          %gABase0 = add nuw nsw i64 %gABase0_r, %aCol
          %gABase1_r = mul nuw nsw i64 %gARow1, %K
          %gABase1 = add nuw nsw i64 %gABase1_r, %aCol
          %sAOff0_r = mul nuw nsw i64 %aRow0, 40
          %sAOff0 = add nuw nsw i64 %sAOff0_r, %aCol
          %sAOff1 = add nuw nsw i64 %sAOff0, 1280
          %sAPtr0 = getelementptr inbounds [2560 x half], [2560 x half] addrspace(3)* @sA, i64 0, i64 %sAOff0
          %sAPtr1 = getelementptr inbounds [2560 x half], [2560 x half] addrspace(3)* @sA, i64 0, i64 %sAOff1
          %sAVec0 = bitcast half addrspace(3)* %sAPtr0 to <8 x half> addrspace(3)*
          %sAVec1 = bitcast half addrspace(3)* %sAPtr1 to <8 x half> addrspace(3)*
          %bRow0 = lshr i64 %tid64, 3
          %bColC = and i64 %tid64, 7
          %bCol = shl nuw nsw i64 %bColC, 3
          %bRow1 = add nuw nsw i64 %bRow0, 16
          %gBCol = add nuw nsw i64 %tgCol64, %bCol
          %gBColBytes = lshr i64 %gBCol, 1
          %bRow0NH = mul nuw nsw i64 %bRow0, %NHalf
          %bRow1NH = mul nuw nsw i64 %bRow1, %NHalf
          %gBBase0 = add nuw nsw i64 %bRow0NH, %gBColBytes
          %gBBase1 = add nuw nsw i64 %bRow1NH, %gBColBytes
          %sBOff0_r = mul nuw nsw i64 %bRow0, 72
          %sBOff0 = add nuw nsw i64 %sBOff0_r, %bCol
          %sBOff1 = add nuw nsw i64 %sBOff0, 1152
          %sBPtr0 = getelementptr inbounds [2304 x half], [2304 x half] addrspace(3)* @sB, i64 0, i64 %sBOff0
          %sBPtr1 = getelementptr inbounds [2304 x half], [2304 x half] addrspace(3)* @sB, i64 0, i64 %sBOff1
          %sBVec0 = bitcast half addrspace(3)* %sBPtr0 to <8 x half> addrspace(3)*
          %sBVec1 = bitcast half addrspace(3)* %sBPtr1 to <8 x half> addrspace(3)*
          %sgRowBit = lshr i32 %sgid, 1
          %sgColBit = and i32 %sgid, 1
          %sgRowB64 = zext i32 %sgRowBit to i64
          %sgRow = shl nuw nsw i64 %sgRowB64, 5
          %sgColB64 = zext i32 %sgColBit to i64
          %sgCol = shl nuw nsw i64 %sgColB64, 5
          %sAReadBase = mul nuw nsw i64 %sgRow, 40
        """
    }

    private static func w4a16Stage(groupShift: Int) -> String {
        """
          %ga0_i = add nuw nsw i64 %gABase0, %k
          %ga1_i = add nuw nsw i64 %gABase1, %k
          %ga0_p = getelementptr inbounds half, half addrspace(1)* %A, i64 %ga0_i
          %ga1_p = getelementptr inbounds half, half addrspace(1)* %A, i64 %ga1_i
          %ga0_v = bitcast half addrspace(1)* %ga0_p to <8 x half> addrspace(1)*
          %ga1_v = bitcast half addrspace(1)* %ga1_p to <8 x half> addrspace(1)*
          %va0 = load <8 x half>, <8 x half> addrspace(1)* %ga0_v, align 16
          %va1 = load <8 x half>, <8 x half> addrspace(1)* %ga1_v, align 16
          store <8 x half> %va0, <8 x half> addrspace(3)* %sAVec0, align 16
          store <8 x half> %va1, <8 x half> addrspace(3)* %sAVec1, align 16
          %gIdx = lshr i64 %k, \(groupShift)
          %gRowOff = mul nuw nsw i64 %gIdx, %N
          %gParamOff = add nuw nsw i64 %gRowOff, %gBCol
          %scP = getelementptr inbounds half, half addrspace(1)* %scales, i64 %gParamOff
          %scV = bitcast half addrspace(1)* %scP to <8 x half> addrspace(1)*
          %gScale = load <8 x half>, <8 x half> addrspace(1)* %scV, align 16
          %zpP = getelementptr inbounds half, half addrspace(1)* %zeros, i64 %gParamOff
          %zpV = bitcast half addrspace(1)* %zpP to <8 x half> addrspace(1)*
          %gZero = load <8 x half>, <8 x half> addrspace(1)* %zpV, align 16
          %kNH = mul nuw nsw i64 %k, %NHalf
          %gb0_i = add nuw nsw i64 %gBBase0, %kNH
          %gb1_i = add nuw nsw i64 %gBBase1, %kNH
          %gb0_p = getelementptr inbounds i8, i8 addrspace(1)* %Bq4, i64 %gb0_i
          %gb1_p = getelementptr inbounds i8, i8 addrspace(1)* %Bq4, i64 %gb1_i
          %gb0_v = bitcast i8 addrspace(1)* %gb0_p to <4 x i8> addrspace(1)*
          %gb1_v = bitcast i8 addrspace(1)* %gb1_p to <4 x i8> addrspace(1)*
          %p4_0 = load <4 x i8>, <4 x i8> addrspace(1)* %gb0_v, align 4
          %p4_1 = load <4 x i8>, <4 x i8> addrspace(1)* %gb1_v, align 4
          %lo0 = and <4 x i8> %p4_0, <i8 15, i8 15, i8 15, i8 15>
          %hi0 = lshr <4 x i8> %p4_0, <i8 4, i8 4, i8 4, i8 4>
          %q8_0 = shufflevector <4 x i8> %lo0, <4 x i8> %hi0, <8 x i32> <i32 0, i32 4, i32 1, i32 5, i32 2, i32 6, i32 3, i32 7>
          %lo1 = and <4 x i8> %p4_1, <i8 15, i8 15, i8 15, i8 15>
          %hi1 = lshr <4 x i8> %p4_1, <i8 4, i8 4, i8 4, i8 4>
          %q8_1 = shufflevector <4 x i8> %lo1, <4 x i8> %hi1, <8 x i32> <i32 0, i32 4, i32 1, i32 5, i32 2, i32 6, i32 3, i32 7>
          %hb0 = uitofp <8 x i8> %q8_0 to <8 x half>
          %hb1 = uitofp <8 x i8> %q8_1 to <8 x half>
          %dz0 = fsub fast <8 x half> %hb0, %gZero
          %dz1 = fsub fast <8 x half> %hb1, %gZero
          %vb0 = fmul fast <8 x half> %dz0, %gScale
          %vb1 = fmul fast <8 x half> %dz1, %gScale
          store <8 x half> %vb0, <8 x half> addrspace(3)* %sBVec0, align 16
          store <8 x half> %vb1, <8 x half> addrspace(3)* %sBVec1, align 16
          tail call void @air.wg.barrier(i32 2, i32 5, i32 1) #3
        """
    }

    private static func flashBody(name: String, causal: Bool) -> String {
        let limitExpr =
            causal
            ? """
              %qPlus1 = add nuw nsw i64 %qRow, 1
              %ltSeq = icmp ult i64 %qPlus1, %seqLen
              %kLimit = select i1 %ltSeq, i64 %qPlus1, i64 %seqLen
            """
            : "  %kLimit = add i64 %seqLen, 0"

        return """
            define void @\(name)(float addrspace(1)* noalias nonnull nocapture noundef readonly "air-buffer-no-alias" %Q, float addrspace(1)* noalias nonnull nocapture noundef readonly "air-buffer-no-alias" %K, float addrspace(1)* noalias nonnull nocapture noundef readonly "air-buffer-no-alias" %V, float addrspace(1)* noalias nonnull nocapture noundef writeonly "air-buffer-no-alias" %O, <4 x i32> addrspace(2)* nocapture noundef readonly align 16 dereferenceable(16) "air-buffer-no-alias" %dims, float addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %scalePtr, i32 noundef %tgx, i32 noundef %lane) local_unnamed_addr #0 {
            entry:
              %d = load <4 x i32>, <4 x i32> addrspace(2)* %dims, align 16
              %seq32 = extractelement <4 x i32> %d, i64 0
              %seqLen = zext i32 %seq32 to i64
              %qRow = zext i32 %tgx to i64
              %inb = icmp ult i64 %qRow, %seqLen
              br i1 %inb, label %work, label %done
            work:
              %scale = load float, float addrspace(2)* %scalePtr, align 4
              %lane64 = zext i32 %lane to i64
              %qBase = shl nuw nsw i64 %qRow, 5
              %qOff = add nuw nsw i64 %qBase, %lane64
              %qPtr = getelementptr inbounds float, float addrspace(1)* %Q, i64 %qOff
              %qVal = load float, float addrspace(1)* %qPtr, align 4
            \(limitExpr)
              %hasWork = icmp ugt i64 %kLimit, 0
              br i1 %hasWork, label %loop, label %store_out
            loop:
              %k = phi i64 [ 0, %work ], [ %kNext, %loop ]
              %mPrev = phi float [ 0xC7EFFFFFE0000000, %work ], [ %mNew, %loop ]
              %lPrev = phi float [ 0.000000e+00, %work ], [ %lNew, %loop ]
              %oPrev = phi float [ 0.000000e+00, %work ], [ %oNew, %loop ]
              %kBase = shl nuw nsw i64 %k, 5
              %kvOff = add nuw nsw i64 %kBase, %lane64
              %kPtr = getelementptr inbounds float, float addrspace(1)* %K, i64 %kvOff
              %kVal = load float, float addrspace(1)* %kPtr, align 4
              %prod = fmul fast float %qVal, %kVal
              %dotRaw = tail call fast float @air.simd_sum.f32(float %prod) #2
              %score = fmul fast float %dotRaw, %scale
              %isGreater = fcmp fast ogt float %score, %mPrev
              %mNew = select i1 %isGreater, float %score, float %mPrev
              %dmPrev = fsub fast float %mPrev, %mNew
              %alpha = tail call fast float @llvm.exp.f32(float %dmPrev) #1
              %dScore = fsub fast float %score, %mNew
              %p = tail call fast float @llvm.exp.f32(float %dScore) #1
              %lScaled = fmul fast float %lPrev, %alpha
              %lNew = fadd fast float %lScaled, %p
              %vPtr = getelementptr inbounds float, float addrspace(1)* %V, i64 %kvOff
              %vVal = load float, float addrspace(1)* %vPtr, align 4
              %oScaled = fmul fast float %oPrev, %alpha
              %pv = fmul fast float %p, %vVal
              %oNew = fadd fast float %oScaled, %pv
              %kNext = add nuw nsw i64 %k, 1
              %cont = icmp ult i64 %kNext, %kLimit
              br i1 %cont, label %loop, label %store_out
            store_out:
              %lFin = phi float [ 1.000000e+00, %work ], [ %lNew, %loop ]
              %oFin = phi float [ 0.000000e+00, %work ], [ %oNew, %loop ]
              %norm = fdiv fast float %oFin, %lFin
              %oPtr = getelementptr inbounds float, float addrspace(1)* %O, i64 %qOff
              store float %norm, float addrspace(1)* %oPtr, align 4
              br label %done
            done:
              ret void
            }

            declare float @llvm.exp.f32(float) #1
            declare float @air.simd_sum.f32(float) #2
            attributes #0 = { mustprogress nofree norecurse nosync nounwind willreturn "frame-pointer"="none" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "unsafe-fp-math"="true" }
            attributes #1 = { nofree nosync nounwind readnone speculatable willreturn }
            attributes #2 = { convergent nounwind readnone }
            """
    }
}
