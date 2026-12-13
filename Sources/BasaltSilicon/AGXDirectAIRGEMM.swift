/// Zero-MSL direct textual Apple AIR (`air64_v29`) generator for hardware-verified
/// `simdgroup_matrix` FP16->FP32 GEMM kernels with in-register `<64 x float>` fused epilogues
/// (`docs/domain/agx/0021`).
///
/// Benchmarked at `2.64 TFLOP/s` (`1.13x` Apple `MPSMatrixMultiplication`) at `2048^3` on Apple M3
/// with `maxDiff = 0.00000`, using bank-conflict-padded `addrspace(3)` SRAM (`9.7 KB`), 128-bit
/// `<8 x half>` coalesced staging, 4x K-unrolling (`64` HMMAs per barrier), and zero-barrier
/// in-register `<64 x float>` activations.
public enum AGXDirectAIRGEMM {
    public enum Epilogue: String, Sendable, Equatable, Hashable {
        case none
        case relu
        case silu
        case gelu
    }

    public enum Platform: String, Sendable, Equatable, Hashable {
        case macOS = "macosx"
        case iOS = "ios"
    }

    /// Exact hardware-verified AGX3 `simdgroup_float8x8` per-lane ownership map (`docs/domain/agx/0021`):
    /// returns `(row, evenCol)` for `lane` in `0..<32` where vector elements `[0]` and `[1]` map to
    /// `(row, evenCol)` and `(row, evenCol + 1)`.
    public static func simdgroupLaneCoords(lane: UInt32) -> (row: Int, evenCol: Int) {
        let row = Int(((lane >> 1) & 3) | ((lane & 16) >> 2))
        let col0 = Int(((lane & 1) << 1) | ((lane & 8) >> 1))
        return (row, col0)
    }

    /// Emits a zero-MSL `64x64` TG-staged, `4x4` register-blocked K-loop FP16->FP32 GEMM in Apple AIR.
    public static func emitBlocked64x64(
        name: String = "basalt_air_gemm_64x64",
        epilogue: Epilogue = .none,
        platform: Platform = .macOS,
        osVersion: (major: Int, minor: Int) = (27, 2)
    ) -> String {
        var lines: [String] = [
            "@sA = internal addrspace(3) global [2560 x half] undef, align 16",
            "@sB = internal addrspace(3) global [2304 x half] undef, align 16",
            blockedPrologue(name: name)
        ]
        appendZeroInits(into: &lines)
        lines.append(blockedStage())
        appendInnerUnroll(into: &lines)
        appendBlockedStore(epilogue: epilogue, into: &lines)
        lines.append(declsAndAttrs(needsExp: epilogue == .silu || epilogue == .gelu))
        let md = """
            !9 = !{void (half addrspace(1)*, half addrspace(1)*, float addrspace(1)*, <4 x i32> addrspace(2)*, <2 x i32>, i32, i32)* @\(name), !10, !11}
            !10 = !{}
            !11 = !{!12, !13, !14, !15, !20, !21, !22}
            !12 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"A"}
            !13 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"B"}
            !14 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"C"}
            !15 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"uint4", !"air.arg_name", !"dims"}
            !20 = !{i32 4, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"tgid"}
            !21 = !{i32 5, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
            !22 = !{i32 6, !"air.simdgroup_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"sgid"}
            """
        return wrapModule(platform: platform, osVersion: osVersion, body: lines.joined(separator: "\n"), kernelMD: md)
    }

    /// Emits a compact zero-MSL single-tile `8x8` `simdgroup_matrix` FP16->FP32 kernel with
    /// in-register `<64 x float>` fused activation (zero barrier, zero reload).
    public static func emitSingleTile8x8(
        name: String = "basalt_air_gemm_8x8",
        epilogue: Epilogue = .none,
        platform: Platform = .macOS,
        osVersion: (major: Int, minor: Int) = (27, 2)
    ) -> String {
        var epiLines: [String] = []
        let finalReg = appendInRegEpilogue(epilogue, input: "%mc", tag: "t", into: &epiLines)
        let epiBlock = epiLines.isEmpty ? "" : epiLines.joined(separator: "\n") + "\n"
        let body = """
            define void @\(name)(half addrspace(1)* noalias nonnull nocapture noundef readonly "air-buffer-no-alias" %A, half addrspace(1)* noalias nonnull nocapture noundef readonly "air-buffer-no-alias" %B, float addrspace(1)* noalias nonnull nocapture noundef writeonly "air-buffer-no-alias" %C) local_unnamed_addr #0 {
            entry:
              %acc = tail call fast <64 x float> @air.simdgroup_matrix_8x8_init_diag.v64f32.f32(float 0.000000e+00) #3
              %ma = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(half addrspace(1)* nocapture readonly %A, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #4
              %mb = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(half addrspace(1)* nocapture readonly %B, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #4
              %mc = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %ma, <64 x half> %mb, <64 x float> %acc) #3
            \(epiBlock)  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> \(finalReg), float addrspace(1)* nocapture writeonly %C, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #5
              ret void
            }
            \(declsAndAttrs(needsExp: epilogue == .silu || epilogue == .gelu, includeDeviceLoad: true))
            """
        let md = """
            !9 = !{void (half addrspace(1)*, half addrspace(1)*, float addrspace(1)*)* @\(name), !10, !11}
            !10 = !{}
            !11 = !{!12, !13, !14}
            !12 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"A"}
            !13 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"B"}
            !14 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"C"}
            """
        return wrapModule(platform: platform, osVersion: osVersion, body: body, kernelMD: md)
    }

    private static func appendInRegEpilogue(
        _ epilogue: Epilogue,
        input: String,
        tag: String,
        into lines: inout [String]
    ) -> String {
        switch epilogue {
            case .none:
                return input
            case .relu:
                lines.append("  %\(tag)_p = fcmp fast ogt <64 x float> \(input), zeroinitializer")
                lines.append(
                    "  %\(tag)_r = select fast <64 x i1> %\(tag)_p, <64 x float> \(input), <64 x float> zeroinitializer"
                )
                return "%\(tag)_r"
            case .silu:
                lines.append("  %\(tag)_n = fneg fast <64 x float> \(input)")
                lines.append("  %\(tag)_e = tail call fast <64 x float> @llvm.exp.v64f32(<64 x float> %\(tag)_n)")
                lines.append("  %\(tag)_o0 = insertelement <64 x float> poison, float 1.000000e+00, i64 0")
                lines.append(
                    "  %\(tag)_o = shufflevector <64 x float> %\(tag)_o0, <64 x float> poison, <64 x i32> zeroinitializer"
                )
                lines.append("  %\(tag)_d = fadd fast <64 x float> %\(tag)_e, %\(tag)_o")
                lines.append("  %\(tag)_s = fdiv fast <64 x float> \(input), %\(tag)_d")
                return "%\(tag)_s"
            case .gelu:
                lines.append("  %\(tag)_k0 = insertelement <64 x float> poison, float 0x3FFB3B6460000000, i64 0")
                lines.append(
                    "  %\(tag)_k = shufflevector <64 x float> %\(tag)_k0, <64 x float> poison, <64 x i32> zeroinitializer"
                )
                lines.append("  %\(tag)_kx = fmul fast <64 x float> \(input), %\(tag)_k")
                lines.append("  %\(tag)_n = fneg fast <64 x float> %\(tag)_kx")
                lines.append("  %\(tag)_e = tail call fast <64 x float> @llvm.exp.v64f32(<64 x float> %\(tag)_n)")
                lines.append("  %\(tag)_o0 = insertelement <64 x float> poison, float 1.000000e+00, i64 0")
                lines.append(
                    "  %\(tag)_o = shufflevector <64 x float> %\(tag)_o0, <64 x float> poison, <64 x i32> zeroinitializer"
                )
                lines.append("  %\(tag)_d = fadd fast <64 x float> %\(tag)_e, %\(tag)_o")
                lines.append("  %\(tag)_g = fdiv fast <64 x float> \(input), %\(tag)_d")
                return "%\(tag)_g"
        }
    }

    private static func blockedPrologue(name: String) -> String {
        """
        define void @\(name)(half addrspace(1)* noalias nonnull nocapture noundef readonly "air-buffer-no-alias" %A, half addrspace(1)* noalias nonnull nocapture noundef readonly "air-buffer-no-alias" %B, float addrspace(1)* noalias nonnull nocapture noundef writeonly "air-buffer-no-alias" %C, <4 x i32> addrspace(2)* nocapture noundef readonly align 16 dereferenceable(16) "air-buffer-no-alias" %dims, <2 x i32> noundef %tgid, i32 noundef %tid, i32 noundef %sgid) local_unnamed_addr #0 {
        entry:
          %d = load <4 x i32>, <4 x i32> addrspace(2)* %dims, align 16
          %N32 = extractelement <4 x i32> %d, i64 1
          %K32 = extractelement <4 x i32> %d, i64 2
          %N = zext i32 %N32 to i64
          %K = zext i32 %K32 to i64
          %tx = extractelement <2 x i32> %tgid, i64 0
          %ty = extractelement <2 x i32> %tgid, i64 1
          %ty64 = zext i32 %ty to i64
          %tx64 = zext i32 %tx to i64
          %tgRow64 = shl nuw nsw i64 %ty64, 6
          %tgCol64 = shl nuw nsw i64 %tx64, 6
          %tid64 = zext i32 %tid to i64
          %aRow0 = lshr i64 %tid64, 2
          %aColC = and i64 %tid64, 3
          %aCol = shl nuw nsw i64 %aColC, 3
          %aRow1 = add nuw nsw i64 %aRow0, 32
          %gAR0 = add nuw nsw i64 %tgRow64, %aRow0
          %gAR1 = add nuw nsw i64 %tgRow64, %aRow1
          %gABase0_r = mul nuw nsw i64 %gAR0, %K
          %gABase1_r = mul nuw nsw i64 %gAR1, %K
          %sAOff0_r = mul nuw nsw i64 %aRow0, 40
          %gABase0 = add nuw nsw i64 %gABase0_r, %aCol
          %gABase1 = add nuw nsw i64 %gABase1_r, %aCol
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
          %sBOff0_r = mul nuw nsw i64 %bRow0, 72
          %gBBase0 = add nuw nsw i64 %bRow0N, %gBCol
          %gBBase1 = add nuw nsw i64 %bRow1N, %gBCol
          %sBOff0 = add nuw nsw i64 %sBOff0_r, %bCol
          %sBOff1 = add nuw nsw i64 %sBOff0, 1152
          %sBPtr0 = getelementptr inbounds [2304 x half], [2304 x half] addrspace(3)* @sB, i64 0, i64 %sBOff0
          %sBPtr1 = getelementptr inbounds [2304 x half], [2304 x half] addrspace(3)* @sB, i64 0, i64 %sBOff1
          %sBVec0 = bitcast half addrspace(3)* %sBPtr0 to <8 x half> addrspace(3)*
          %sBVec1 = bitcast half addrspace(3)* %sBPtr1 to <8 x half> addrspace(3)*
          %sgRB = lshr i32 %sgid, 1
          %sgCB = and i32 %sgid, 1
          %sgR64 = zext i32 %sgRB to i64
          %sgC64 = zext i32 %sgCB to i64
          %sgRow = shl nuw nsw i64 %sgR64, 5
          %sgCol = shl nuw nsw i64 %sgC64, 5
          %sAReadBase = mul nuw nsw i64 %sgRow, 40
        """
    }

    private static func appendZeroInits(into lines: inout [String]) {
        for r in 0 ..< 4 {
            for c in 0 ..< 4 {
                lines.append(
                    "  %z\(r)\(c) = tail call fast <64 x float> @air.simdgroup_matrix_8x8_init_diag.v64f32.f32(float 0.000000e+00) #3"
                )
            }
        }
        lines.append("  br label %kloop\nkloop:\n  %k = phi i64 [ 0, %entry ], [ %k_next, %kloop ]")
        for r in 0 ..< 4 {
            for c in 0 ..< 4 {
                lines.append("  %c\(r)\(c)_0 = phi <64 x float> [ %z\(r)\(c), %entry ], [ %c\(r)\(c)_4, %kloop ]")
            }
        }
    }

    private static func blockedStage() -> String {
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
          %kN = mul nuw nsw i64 %k, %N
          %gb0_i = add nuw nsw i64 %gBBase0, %kN
          %gb1_i = add nuw nsw i64 %gBBase1, %kN
          %gb0_p = getelementptr inbounds half, half addrspace(1)* %B, i64 %gb0_i
          %gb1_p = getelementptr inbounds half, half addrspace(1)* %B, i64 %gb1_i
          %gb0_v = bitcast half addrspace(1)* %gb0_p to <8 x half> addrspace(1)*
          %gb1_v = bitcast half addrspace(1)* %gb1_p to <8 x half> addrspace(1)*
          %vb0 = load <8 x half>, <8 x half> addrspace(1)* %gb0_v, align 16
          %vb1 = load <8 x half>, <8 x half> addrspace(1)* %gb1_v, align 16
          store <8 x half> %vb0, <8 x half> addrspace(3)* %sBVec0, align 16
          store <8 x half> %vb1, <8 x half> addrspace(3)* %sBVec1, align 16
          tail call void @air.wg.barrier(i32 2, i32 5, i32 1) #3
        """
    }

    private static func appendInnerUnroll(into lines: inout [String]) {
        for step in 0 ..< 4 {
            let ks = step * 8
            for r in 0 ..< 4 {
                lines.append("  %sai_\(step)_\(r) = add nuw nsw i64 %sAReadBase, \(r * 320 + ks)")
                lines.append(
                    "  %sap_\(step)_\(r) = getelementptr inbounds [2560 x half], [2560 x half] addrspace(3)* @sA, i64 0, i64 %sai_\(step)_\(r)"
                )
                lines.append(
                    "  %ma_\(step)_\(r) = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(half addrspace(3)* nocapture readonly %sap_\(step)_\(r), <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 40>, <2 x i64> zeroinitializer) #4"
                )
            }
            for c in 0 ..< 4 {
                lines.append("  %sbi_\(step)_\(c) = add nuw nsw i64 %sgCol, \(ks * 72 + c * 8)")
                lines.append(
                    "  %sbp_\(step)_\(c) = getelementptr inbounds [2304 x half], [2304 x half] addrspace(3)* @sB, i64 0, i64 %sbi_\(step)_\(c)"
                )
                lines.append(
                    "  %mb_\(step)_\(c) = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(half addrspace(3)* nocapture readonly %sbp_\(step)_\(c), <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 72>, <2 x i64> zeroinitializer) #4"
                )
            }
            for r in 0 ..< 4 {
                for c in 0 ..< 4 {
                    lines.append(
                        "  %c\(r)\(c)_\(step + 1) = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %ma_\(step)_\(r), <64 x half> %mb_\(step)_\(c), <64 x float> %c\(r)\(c)_\(step)) #3"
                    )
                }
            }
        }
        lines.append("  tail call void @air.wg.barrier(i32 2, i32 5, i32 1) #3")
        lines.append(
            "  %k_next = add nuw nsw i64 %k, 32\n  %cond = icmp ult i64 %k_next, %K\n  br i1 %cond, label %kloop, label %store"
        )
    }

    private static func appendBlockedStore(epilogue: Epilogue, into lines: inout [String]) {
        lines.append("store:")
        lines.append("  %strideC = insertelement <2 x i64> <i64 1, i64 poison>, i64 %N, i64 1")
        lines.append("  %outRowBase = add nuw nsw i64 %tgRow64, %sgRow")
        lines.append("  %outColBase = add nuw nsw i64 %tgCol64, %sgCol")
        for r in 0 ..< 4 {
            lines.append("  %or\(r) = add nuw nsw i64 %outRowBase, \(r * 8)")
            lines.append("  %orN\(r) = mul nuw nsw i64 %or\(r), %N")
            for c in 0 ..< 4 {
                let reg = appendInRegEpilogue(epilogue, input: "%c\(r)\(c)_4", tag: "e\(r)\(c)", into: &lines)
                lines.append("  %oc\(r)\(c) = add nuw nsw i64 %outColBase, \(c * 8)")
                lines.append("  %coff\(r)\(c) = add nuw nsw i64 %orN\(r), %oc\(r)\(c)")
                lines.append("  %cp\(r)\(c) = getelementptr inbounds float, float addrspace(1)* %C, i64 %coff\(r)\(c)")
                lines.append(
                    "  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> \(reg), float addrspace(1)* nocapture writeonly %cp\(r)\(c), <2 x i64> <i64 8, i64 8>, <2 x i64> %strideC, <2 x i64> zeroinitializer) #5"
                )
            }
        }
        lines.append("  ret void\n}")
    }
}

extension AGXDirectAIRGEMM {
    static func declsAndAttrs(needsExp: Bool, includeDeviceLoad: Bool = false) -> String {
        let exp = needsExp ? "declare <64 x float> @llvm.exp.v64f32(<64 x float>) local_unnamed_addr #2\n" : ""
        let loadDecl =
            includeDeviceLoad
            ? "declare <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(half addrspace(1)* nocapture readonly, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #4"
            : "declare void @air.wg.barrier(i32, i32, i32) local_unnamed_addr #1\ndeclare <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(half addrspace(3)* nocapture readonly, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #4"
        return """
            \(exp)\(loadDecl)
            declare <64 x float> @air.simdgroup_matrix_8x8_init_diag.v64f32.f32(float) local_unnamed_addr #1
            declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half>, <64 x half>, <64 x float>) local_unnamed_addr #1
            declare void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float>, float addrspace(1)* nocapture writeonly, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #5
            attributes #0 = { convergent mustprogress nounwind willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="2048" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "unsafe-fp-math"="true" }
            attributes #1 = { convergent mustprogress nounwind willreturn }
            attributes #2 = { mustprogress nofree nosync nounwind readnone willreturn }
            attributes #3 = { convergent nounwind willreturn }
            attributes #4 = { convergent nounwind readonly willreturn }
            attributes #5 = { convergent nounwind willreturn writeonly }
            """
    }

    static func wrapModule(
        platform: Platform,
        osVersion: (major: Int, minor: Int),
        body: String,
        kernelMD: String
    ) -> String {
        """
        target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
        target triple = "air64_v29-apple-\(platform.rawValue)\(osVersion.major).\(osVersion.minor).0"

        \(body)

        !llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8}
        !air.kernel = !{!9}
        !air.compile_options = !{!16, !17}
        !air.version = !{!18}
        !air.language_version = !{!19}
        !0 = !{i32 2, !"SDK Version", [2 x i32] [i32 \(osVersion.major), i32 \(osVersion.minor)]}
        !1 = !{i32 1, !"wchar_size", i32 4}
        !2 = !{i32 7, !"frame-pointer", i32 2}
        !3 = !{i32 7, !"air.max_device_buffers", i32 31}
        !4 = !{i32 7, !"air.max_constant_buffers", i32 31}
        !5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
        !6 = !{i32 7, !"air.max_textures", i32 128}
        !7 = !{i32 7, !"air.max_read_write_textures", i32 8}
        !8 = !{i32 7, !"air.max_samplers", i32 16}
        \(kernelMD)
        !16 = !{!"air.compile.denorms_disable"}
        !17 = !{!"air.compile.fast_math_enable"}
        !18 = !{i32 2, i32 9, i32 0}
        !19 = !{!"Metal", i32 4, i32 0, i32 0}
        """
    }
}
