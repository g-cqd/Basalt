import BasaltCore
import Foundation

extension ANEFullTransformerProgram.Builder {
    /// Updates a resident MIL `state<tensor<fp16, [1, kvDim, 1, pastC]>>` buffer in place at the
    /// active decode position via `slice_update` (`kv_beg = [0,0,0,pos]`, `kv_end = [1,kvDim,1,pos+1]`).
    /// When `seq > 1` (e.g., `S_pad = 4` to avoid M5 `0xe00002c2`), slices valid column `0..<1` first
    /// so padding lanes never overwrite neighboring KV slots.
    mutating func updateResidentStateKV(
        stateName: String, current: String, stem: String
    ) -> String {
        let stateSym = emitter.symbols.identifier(for: stateName)
        let begSym = emitter.symbols.identifier(for: "kv_beg")
        let endSym = emitter.symbols.identifier(for: "kv_end")
        let dims = [1, kvDim, 1, pastC]
        let validCurrent: String
        if seq > 1 {
            let slBeg = emitter.int32VectorConstant([0, 0, 0, 0], stem: "kv_s0")
            let slEnd = emitter.int32VectorConstant([1, kvDim, 1, 1], stem: "kv_s1_\(kvDim)")
            validCurrent = emitOp(
                "slice_by_index", dims: [1, kvDim, 1, 1],
                args: [("begin", slBeg), ("end", slEnd), ("x", current)],
                stem: "\(stem)_tok0")
        } else {
            validCurrent = current
        }
        let old = emitOp("read_state", dims: dims, args: [("input", stateSym)], stem: "\(stem)_rd")
        let updated = emitOp(
            "slice_update", dims: dims,
            args: [("begin", begSym), ("end", endSym), ("update", validCurrent), ("x", old)],
            stem: "\(stem)_up")
        emitter.writeState(state: stateSym, data: updated)
        return updated
    }

    mutating func concatPastKV(pastName: String, current: String, stem: String) -> String {
        emitConcat(
            [emitter.symbols.identifier(for: pastName), current],
            axis: scalars.catSeqAxis, dims: [1, kvDim, 1, totalK], stem: stem)
    }

    mutating func sliceHead(_ x: String, head h: Int, seqLen: Int, stem: String) -> String {
        let start = h * hd
        let beg = emitter.int32VectorConstant([0, start, 0, 0], stem: "sb_\(start)")
        let end = emitter.int32VectorConstant([1, start + hd, 1, seqLen], stem: "se_\(start)_\(seqLen)")
        return emitOp(
            "slice_by_index", dims: [1, hd, 1, seqLen], args: [("begin", beg), ("end", end), ("x", x)], stem: stem)
    }

    mutating func sliceAndSqueeze(_ x: String, head h: Int, seqLen: Int, stem: String) -> String {
        let sl = sliceHead(x, head: h, seqLen: seqLen, stem: "\(stem)_s")
        return emitOp("squeeze", dims: [hd, seqLen], args: [("axes", scalars.sqAxes), ("x", sl)], stem: "\(stem)_2d")
    }

    mutating func emitRMSNorm(_ x: String, gain: String?, channels: Int, stem: String) -> String {
        let dims = [1, channels, 1, seq]
        // Scale by 1/64 before squaring so activation outliers up to 16,384 cannot overflow FP16
        // (`256^2 > 65504 -> +inf -> rsqrt(+inf) = 0 -> ±0.0`), while staying 100% FP16 on ANE.
        // `(x/64) * rsqrt(mean((x/64)^2) + eps/4096) == x * rsqrt(mean(x^2) + eps)`.
        let xs = emitBinary("mul", x, scalars.rmsScaleDown, dims: dims, stem: "\(stem)_xs")
        let sq = emitBinary("mul", xs, xs, dims: dims, stem: "\(stem)_sq")
        let ms = emitOp(
            "reduce_mean", dims: [1, 1, 1, seq],
            args: [("axes", scalars.normAxis), ("keep_dims", scalars.keepDims), ("x", sq)], stem: "\(stem)_ms")
        let inv = emitOp(
            "rsqrt", dims: [1, 1, 1, seq], args: [("epsilon", scalars.rmsScaledEps), ("x", ms)], stem: "\(stem)_inv")
        let nrm = emitBinary("mul", xs, inv, dims: dims, stem: "\(stem)_n")
        guard let gain else { return nrm }
        return emitBinary("mul", nrm, gain, dims: dims, stem: "\(stem)_g")
    }

    mutating func emitPerHeadRMSNorm(_ x: String, gain: String, heads: Int, stem: String) -> String {
        let parts = (0 ..< heads)
            .map { h in
                emitRMSNorm(
                    sliceHead(x, head: h, seqLen: seq, stem: "\(stem)_s\(h)"), gain: gain, channels: hd,
                    stem: "\(stem)_h\(h)")
            }
        return parts.count == 1
            ? parts[0]
            : emitConcat(parts, axis: scalars.catAxis, dims: [1, heads * hd, 1, seq], stem: "\(stem)_c")
    }

    mutating func emitRoPE(
        _ x: String, spec r: ANEFullTransformerProgram.RoPESpec, stem: String
    ) -> String {
        let turned = emitConv(x, w: constID[r.rotKey]!, outC: r.channels, groups: r.groups, stem: "\(stem)_r")
        let dims = [1, r.channels, 1, seq]
        let p1 = emitBinary("mul", x, emitter.symbols.identifier(for: r.cosName), dims: dims, stem: "\(stem)_c")
        let p2 = emitBinary("mul", turned, emitter.symbols.identifier(for: r.sinName), dims: dims, stem: "\(stem)_s")
        return emitBinary("add", p1, p2, dims: dims, stem: stem)
    }
}
