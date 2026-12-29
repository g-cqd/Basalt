import BasaltCore
import Foundation

/// Builds a **full, fused multi-layer transformer MIL program** for Apple Neural Engine — including
/// RMSNorm, Q/K/V/O 1×1 conv projections (FP16 or INT8 `constexpr_affine_dequantize`), optional
/// QK-norm, grouped-conv RoPE, full multi-head GQA causal attention (`Q·Kᵀ + mask -> softmax -> P·V`),
/// SwiGLU/GeGLU FFN, optional final RMSNorm, and per-layer rotated `K_new`/`V_new` outputs.
struct ANEFullTransformerProgram {
    struct StageSpec {
        let layerRange: Range<Int>
        let sequenceLength: Int
        let pastCapacity: Int
        let includeFinalNorm: Bool
        /// When `true`, KV caches are MIL `state<tensor<fp16, [1, kvDim, 1, pastCapacity]>>`
        /// inout buffers updated in-place on device via `read_state` / `write_state` (for `e5rt`
        /// chained single-submit decode streams).
        let useResidentStateKV: Bool

        init(
            layerRange: Range<Int>,
            sequenceLength: Int,
            pastCapacity: Int,
            includeFinalNorm: Bool,
            useResidentStateKV: Bool = false
        ) {
            self.layerRange = layerRange
            self.sequenceLength = sequenceLength
            self.pastCapacity = pastCapacity
            self.includeFinalNorm = includeFinalNorm
            self.useResidentStateKV = useResidentStateKV
        }
    }

    static func build(
        weights: ModelWeights,
        support: ArchitectureSupport,
        spec: StageSpec
    ) throws(EngineError) -> MILProgram {
        var builder = try Builder(weights: weights, support: support, spec: spec)
        return try builder.finish()
    }
}

extension ANEFullTransformerProgram {
    enum ConstantDecl {
        case fp16(name: String, dims: [Int])
        case int8(name: String, scaleName: String, dims: [Int])
        case int4(name: String, scaleName: String, dims: [Int])
    }

    struct ProjectionSpec {
        let tag: String
        let tensor: String
        let outC: Int
        let inC: Int
    }

    struct RoPESpec {
        let rotKey: String
        let cosName: String
        let sinName: String
        let channels: Int
        let groups: String
    }

    struct SharedScalars {
        let padType: String
        let strides: String
        let padding: String
        let dilations: String
        let g1: String
        let gQ: String
        let gK: String
        let normAxis: String
        let keepDims: String
        let sqAxes: String
        let trFalse: String
        let trTrue: String
        let smAxis: String
        let catAxis: String
        let catSeqAxis: String
        let interleaveFalse: String
        let epsStr: String
        let rmsScaleDown: String
        let rmsScaledEps: String
        let attnScale: String
        let pvPrescale: String
        let pvUnscale: String
        let geluHalf: String
        let geluOne: String
        let geluCoeff: String
        let geluSqrt2OverPi: String
    }

    struct Builder {
        let weights: ModelWeights
        let arch: ArchitectureMetadata
        let spec: StageSpec
        let dim: Int
        let ffn: Int
        let nH: Int
        let nKV: Int
        let hd: Int
        let qDim: Int
        let kvDim: Int
        let seq: Int
        let pastC: Int
        let totalK: Int

        var emitter = MILEmitter()
        var blobEntries: [(name: String, dtype: ANEWeightsBlob.BlobDataType, bytes: Data)] = []
        var constantSpecs: [ConstantDecl] = []
        var constID: [String: String] = [:]
        var scalars: SharedScalars
        var outputSpecs: [(name: String, id: String, dims: [Int])] = []

        init(
            weights: ModelWeights, support: ArchitectureSupport, spec: StageSpec
        ) throws(EngineError) {
            let a = weights.architecture
            guard spec.sequenceLength > 0, a.headCount > 0, a.keyValueHeadCount > 0,
                a.headCount % a.keyValueHeadCount == 0, a.headDimension > 0, a.headDimension % 2 == 0
            else {
                throw EngineError.invalidShape(
                    dimensions: [a.embeddingDimension, a.headCount, a.keyValueHeadCount, a.headDimension])
            }
            (self.weights, self.arch, self.spec) = (weights, a, spec)
            (self.dim, self.ffn, self.nH, self.nKV, self.hd) = (
                a.embeddingDimension, a.feedForwardDimension, a.headCount, a.keyValueHeadCount, a.headDimension
            )
            (self.qDim, self.kvDim) = (a.headCount * a.headDimension, a.keyValueHeadCount * a.headDimension)
            (self.seq, self.pastC, self.totalK) = (
                spec.sequenceLength, spec.pastCapacity,
                spec.useResidentStateKV ? spec.pastCapacity : (spec.pastCapacity + spec.sequenceLength)
            )
            var initEmitter = MILEmitter()
            self.scalars = try Self.makeSharedScalars(
                emitter: &initEmitter, arch: a, support: support)
            self.emitter = initEmitter
            try packAllConstants()
        }

        mutating func finish() throws(EngineError) -> MILProgram {
            let blob =
                spec.useResidentStateKV
                ? ANEWeightsBlob(typedConstants: blobEntries)
                : ANEWeightsBlob(constants: blobEntries.map { ($0.name, $0.bytes) })
            for decl in constantSpecs { try bindConstant(decl, in: blob) }
            let (signature, inputBindings) = try emitInputs()
            var cur = emitter.symbols.identifier(for: "x")
            for idx in spec.layerRange { cur = emitTransformerBlock(layer: idx, input: cur) }
            if spec.includeFinalNorm {
                cur = emitRMSNorm(cur, gain: constID["final_norm"], channels: dim, stem: "final_n")
            }
            if spec.useResidentStateKV {
                let outSym = emitter.symbols.identifier(for: "out")
                emitter.operation("identity", result: outSym, dimensions: [1, dim, 1, seq], arguments: [("x", cur)])
                cur = outSym
            }
            outputSpecs.insert(("out", cur, [1, dim, 1, seq]), at: 0)
            let (returns, outputBindings) = try finalizeOutputs()
            return MILProgram(
                text: emitter.program(signature: signature, returns: returns),
                weights: blob.bytes,
                inputs: inputBindings.sorted(by: MILBinding.precedes),
                outputs: outputBindings.sorted(by: MILBinding.precedes))
        }
    }
}

extension ANEFullTransformerProgram.Builder {
    mutating func packAllConstants() throws(EngineError) {
        let rotSpecs = nKV == nH ? [("rope_rot_q", nH, qDim)] : [("rope_rot_q", nH, qDim), ("rope_rot_k", nKV, kvDim)]
        for (name, heads, width) in rotSpecs {
            blobEntries.append(
                (
                    name, .fp16,
                    MILLowering.rotationKernel(headDimension: hd, heads: heads, pairing: arch.ropePairing)
                ))
            constantSpecs.append(.fp16(name: name, dims: [width, hd, 1, 1]))
        }
        for idx in spec.layerRange { try packLayerWeights(layer: idx) }
        if spec.includeFinalNorm {
            let name = weights.contains("output_norm.weight") ? "output_norm.weight" : "model.norm.weight"
            try addVector("final_norm", tensor: name, width: dim)
        }
    }

    private mutating func packLayerWeights(layer idx: Int) throws(EngineError) {
        let names = try LayerTensorNames(layer: idx, in: weights)
        let p = "l\(idx)"
        let vectors: [(String, String?, Int)] = [
            ("\(p)_an", names.attentionNorm, dim), ("\(p)_qb", names.queryBias, qDim),
            ("\(p)_kb", names.keyBias, kvDim), ("\(p)_vb", names.valueBias, kvDim),
            ("\(p)_ob", names.attentionOutputBias, dim), ("\(p)_qn", names.queryNorm, hd),
            ("\(p)_kn", names.keyNorm, hd), ("\(p)_fn", names.feedForwardNorm, dim)
        ]
        for (tag, tensorName, width) in vectors {
            if let tensorName { try addVector(tag, tensor: tensorName, width: width) }
        }
        let projections: [ANEFullTransformerProgram.ProjectionSpec] = [
            .init(tag: "\(p)_wq", tensor: names.query, outC: qDim, inC: dim),
            .init(tag: "\(p)_wk", tensor: names.key, outC: kvDim, inC: dim),
            .init(tag: "\(p)_wv", tensor: names.value, outC: kvDim, inC: dim),
            .init(tag: "\(p)_wo", tensor: names.attentionOutput, outC: dim, inC: qDim),
            .init(tag: "\(p)_wg", tensor: names.gate, outC: ffn, inC: dim),
            .init(tag: "\(p)_wu", tensor: names.up, outC: ffn, inC: dim),
            .init(tag: "\(p)_wd", tensor: names.down, outC: dim, inC: ffn)
        ]
        for proj in projections {
            try addProjection(proj.tag, view: try weights.view(of: proj.tensor), outC: proj.outC, inC: proj.inC)
        }
    }

    private mutating func addVector(_ name: String, tensor: String, width: Int) throws(EngineError) {
        blobEntries.append((name, .fp16, try Self.fp16Bytes(of: try weights.view(of: tensor))))
        constantSpecs.append(.fp16(name: name, dims: [1, width, 1, 1]))
    }

    private mutating func addProjection(
        _ name: String, view: TensorView, outC: Int, inC: Int
    ) throws(EngineError) {
        let dims = [outC, inC, 1, 1]
        if view.quantisation == .none(.float16) {
            blobEntries.append((name, .fp16, view.bytes))
            constantSpecs.append(.fp16(name: name, dims: dims))
            return
        }
        // Native ANE per-channel INT4 (`constexpr_blockwise_shift_scale`) is gated to 4-bit
        // weight checkpoints with even `inC` (nibble-aligned rows) — verified on M1 (`h13g`),
        // M2 Pro (`h14s`), and M3 (`h15g`). Halves weight footprint vs INT8 (4× vs FP16).
        if inC.isMultiple(of: 2), Self.isNativeInt4Quantisation(view.quantisation) {
            let (qData, sHalves) = try Self.packInt4PerChannel(view, outC: outC, inC: inC)
            let sData = sHalves.withUnsafeBytes { raw in unsafe Data(raw) }
            let scaleName = "\(name).__s"
            blobEntries.append((name, .int4, qData))
            blobEntries.append((scaleName, .fp16, sData))
            constantSpecs.append(.int4(name: name, scaleName: scaleName, dims: dims))
            return
        }
        let (qData, sData) = try Self.packInt8PerChannel(view, outC: outC, inC: inC)
        let scaleName = "\(name).__s"
        blobEntries.append((name, .int8, qData))
        blobEntries.append((scaleName, .fp16, sData))
        constantSpecs.append(.int8(name: name, scaleName: scaleName, dims: dims))
    }

    mutating func bindConstant(
        _ decl: ANEFullTransformerProgram.ConstantDecl, in blob: ANEWeightsBlob
    ) throws(EngineError) {
        switch decl {
            case .fp16(let name, let dims):
                let id = try reserveConstantID(name, in: blob)
                emitter.blobConstant(identifier: id.sym, dimensions: dims, headerOffset: id.off)
            case .int8(let name, let scaleName, let dims):
                let id = try reserveConstantID(name, in: blob)
                guard let sOff = blob.headerOffset(of: scaleName) else {
                    throw EngineError.missingTensor(name: scaleName)
                }
                emitter.affineDequantizeConstant(
                    identifier: id.sym, dimensions: dims, quantizedOffset: id.off, scaleOffset: sOff)
            case .int4(let name, let scaleName, let dims):
                let id = try reserveConstantID(name, in: blob)
                guard let sOff = blob.headerOffset(of: scaleName) else {
                    throw EngineError.missingTensor(name: scaleName)
                }
                emitter.blockwiseInt4Constant(
                    identifier: id.sym, dimensions: dims, quantizedOffset: id.off, scaleOffset: sOff)
        }
    }

    private mutating func reserveConstantID(
        _ name: String, in blob: ANEWeightsBlob
    ) throws(EngineError) -> (sym: String, off: UInt64) {
        guard let off = blob.headerOffset(of: name) else { throw EngineError.missingTensor(name: name) }
        let sym = emitter.symbols.identifier(for: name)
        constID[name] = sym
        return (sym, off)
    }

    static func makeSharedScalars(
        emitter: inout MILEmitter, arch: ArchitectureMetadata, support: ArchitectureSupport
    ) throws(EngineError) -> ANEFullTransformerProgram.SharedScalars {
        ANEFullTransformerProgram.SharedScalars(
            padType: emitter.stringConstant("valid", stem: "c_pt"),
            strides: emitter.int32VectorConstant([1, 1], stem: "c_st"),
            padding: emitter.int32VectorConstant([0, 0, 0, 0], stem: "c_pd"),
            dilations: emitter.int32VectorConstant([1, 1], stem: "c_dl"),
            g1: emitter.int32Constant(1, stem: "c_g1"),
            gQ: emitter.int32Constant(arch.headCount, stem: "c_gq"),
            gK: emitter.int32Constant(arch.keyValueHeadCount, stem: "c_gk"),
            normAxis: emitter.int32VectorConstant([1], stem: "n_ax"),
            keepDims: emitter.boolConstant(true, stem: "n_kd"),
            sqAxes: emitter.int32VectorConstant([0, 2], stem: "sq_ax"),
            trFalse: emitter.boolConstant(false, stem: "tr_f"),
            trTrue: emitter.boolConstant(true, stem: "tr_t"),
            smAxis: emitter.int32Constant(1, stem: "sm_ax"),
            catAxis: emitter.int32Constant(1, stem: "cat_c"),
            catSeqAxis: emitter.int32Constant(3, stem: "cat_s"),
            interleaveFalse: emitter.boolConstant(false, stem: "cat_if"),
            epsStr: try emitter.floatConstant(arch.normEpsilon, type: "fp32", stem: "eps"),
            rmsScaleDown: try emitter.floatConstant(1.0 / 64.0, type: "fp16", stem: "rmsdn"),
            rmsScaledEps: try emitter.floatConstant(arch.normEpsilon / 4096.0, type: "fp32", stem: "rmseps"),
            attnScale: try emitter.floatConstant(
                support.attentionScale / Float(arch.headDimension).squareRoot(),
                type: "fp16", stem: "ascale"),
            pvPrescale: try emitter.floatConstant(64.0, type: "fp16", stem: "pv_up"),
            pvUnscale: try emitter.floatConstant(1.0 / 64.0, type: "fp16", stem: "pv_dn"),
            geluHalf: try emitter.floatConstant(0.5, type: "fp16", stem: "g_half"),
            geluOne: try emitter.floatConstant(1.0, type: "fp16", stem: "g_one"),
            geluCoeff: try emitter.floatConstant(0.044715, type: "fp16", stem: "g_c"),
            geluSqrt2OverPi: try emitter.floatConstant(0.79788456, type: "fp16", stem: "g_k"))
    }

    mutating func emitInputs() throws(EngineError) -> ([String], [MILBinding]) {
        var specs: [(String, [Int])] = [
            ("x", [1, dim, 1, seq]), ("qcos", [1, qDim, 1, seq]), ("qsin", [1, qDim, 1, seq]),
            ("kcos", [1, kvDim, 1, seq]), ("ksin", [1, kvDim, 1, seq]), ("mask", [seq, totalK])
        ]
        if !spec.useResidentStateKV, pastC > 0 {
            for idx in spec.layerRange {
                specs.append(("kc_\(idx)", [1, kvDim, 1, pastC]))
                specs.append(("vc_\(idx)", [1, kvDim, 1, pastC]))
            }
        }
        var sig: [String] = []
        var binds: [MILBinding] = []
        for (name, dims) in specs {
            let id = emitter.symbols.identifier(for: name)
            let layout = try ANETensorLayout.classify(milDimensions: dims, of: name)
            sig.append("\(layout.milType) \(id)")
            binds.append(MILBinding(name: name, milIdentifier: id, layout: layout))
        }
        if spec.useResidentStateKV, pastC > 0 {
            let begID = emitter.symbols.identifier(for: "kv_beg")
            let endID = emitter.symbols.identifier(for: "kv_end")
            sig.append("tensor<int32, [4]> \(begID)")
            sig.append("tensor<int32, [4]> \(endID)")
            for idx in spec.layerRange {
                for prefix in ["kc", "vc"] {
                    let name = "\(prefix)_\(idx)"
                    let id = emitter.symbols.identifier(for: name)
                    let layout = try ANETensorLayout.classify(
                        milDimensions: [1, kvDim, 1, pastC], of: name)
                    sig.append("state<\(layout.milType)> \(id)")
                }
            }
        }
        return (sig, binds)
    }

    func finalizeOutputs() throws(EngineError) -> ([String], [MILBinding]) {
        var binds: [MILBinding] = []
        var rets: [String] = []
        for out in outputSpecs {
            let layout = try ANETensorLayout.classify(milDimensions: out.dims, of: out.name)
            binds.append(MILBinding(name: out.name, milIdentifier: out.id, layout: layout))
            rets.append(out.id)
        }
        return (rets, binds)
    }

    private static func fp16Bytes(of view: TensorView) throws(EngineError) -> Data {
        if view.quantisation == .none(.float16) { return view.bytes }
        let halves = try view.materialisedFloat32().map { Float16($0) }
        return halves.withUnsafeBytes { raw in unsafe Data(raw) }
    }
}

// MARK: - Block & MIL Operation Emission

extension ANEFullTransformerProgram.Builder {
    mutating func emitTransformerBlock(layer idx: Int, input cur: String) -> String {
        let p = "l\(idx)"
        let attnIn = emitRMSNorm(cur, gain: constID["\(p)_an"], channels: dim, stem: "\(p)_an")
        var q = emitLinear(attnIn, weightKey: "\(p)_wq", biasKey: "\(p)_qb", outC: qDim, stem: "\(p)_q")
        var k = emitLinear(attnIn, weightKey: "\(p)_wk", biasKey: "\(p)_kb", outC: kvDim, stem: "\(p)_k")
        let v = emitLinear(attnIn, weightKey: "\(p)_wv", biasKey: "\(p)_vb", outC: kvDim, stem: "\(p)_v")
        if let qn = constID["\(p)_qn"] { q = emitPerHeadRMSNorm(q, gain: qn, heads: nH, stem: "\(p)_qn") }
        if let kn = constID["\(p)_kn"] { k = emitPerHeadRMSNorm(k, gain: kn, heads: nKV, stem: "\(p)_kn") }

        let kRotKey = (nKV == nH) ? "rope_rot_q" : "rope_rot_k"
        q = emitRoPE(
            q,
            spec: .init(rotKey: "rope_rot_q", cosName: "qcos", sinName: "qsin", channels: qDim, groups: scalars.gQ),
            stem: "\(p)_qr")
        k = emitRoPE(
            k,
            spec: .init(rotKey: kRotKey, cosName: "kcos", sinName: "ksin", channels: kvDim, groups: scalars.gK),
            stem: "\(p)_kr")

        if !spec.useResidentStateKV {
            outputSpecs.append(("k_\(idx)", k, [1, kvDim, 1, seq]))
            outputSpecs.append(("v_\(idx)", v, [1, kvDim, 1, seq]))
        }

        let ctx = emitMultiHeadAttention(layer: idx, q: q, k: k, v: v)
        let oProj = emitLinear(ctx, weightKey: "\(p)_wo", biasKey: "\(p)_ob", outC: dim, stem: "\(p)_o")
        let afterAttn = emitBinary("add", cur, oProj, dims: [1, dim, 1, seq], stem: "\(p)_ha")
        return emitFFNBlock(prefix: p, afterAttn: afterAttn)
    }

    private mutating func emitMultiHeadAttention(
        layer idx: Int, q: String, k: String, v: String
    ) -> String {
        let p = "l\(idx)"
        let kFull: String
        let vFull: String
        if spec.useResidentStateKV, pastC > 0 {
            kFull = updateResidentStateKV(stateName: "kc_\(idx)", current: k, stem: "\(p)_kf")
            vFull = updateResidentStateKV(stateName: "vc_\(idx)", current: v, stem: "\(p)_vf")
        } else {
            kFull = pastC > 0 ? concatPastKV(pastName: "kc_\(idx)", current: k, stem: "\(p)_kf") : k
            vFull = pastC > 0 ? concatPastKV(pastName: "vc_\(idx)", current: v, stem: "\(p)_vf") : v
        }

        let kHeads = (0 ..< nKV).map { sliceAndSqueeze(kFull, head: $0, seqLen: totalK, stem: "\(p)_k\($0)") }
        let vHeads = (0 ..< nKV).map { sliceAndSqueeze(vFull, head: $0, seqLen: totalK, stem: "\(p)_v\($0)") }
        let gqaGroup = nH / nKV
        let headOuts = (0 ..< nH)
            .map { h in
                emitSingleHeadAttention(
                    prefix: "\(p)_h\(h)",
                    q2d: sliceAndSqueeze(q, head: h, seqLen: seq, stem: "\(p)_q\(h)"),
                    k2d: kHeads[h / gqaGroup],
                    v2d: vHeads[h / gqaGroup])
            }
        return headOuts.count == 1
            ? headOuts[0]
            : emitConcat(headOuts, axis: scalars.catAxis, dims: [1, qDim, 1, seq], stem: "\(p)_ctx")
    }

    private mutating func emitSingleHeadAttention(
        prefix p: String, q2d: String, k2d: String, v2d: String
    ) -> String {
        let sc = emitMatmul(q2d, k2d, trX: scalars.trTrue, trY: scalars.trFalse, dims: [seq, totalK], stem: "\(p)_sc")
        let scaled = emitBinary("mul", sc, scalars.attnScale, dims: [seq, totalK], stem: "\(p)_ss")
        let masked = emitBinary(
            "add", scaled, emitter.symbols.identifier(for: "mask"), dims: [seq, totalK], stem: "\(p)_sm")
        let probs = emitOp(
            "softmax", dims: [seq, totalK], args: [("axis", scalars.smAxis), ("x", masked)], stem: "\(p)_pr")
        // Prescale attention probabilities by 64 before FP16 `V @ P^T` and undo by `1/64` after:
        // avoids ANE FP16 small-product underflow over long contexts (cuts 4K-key L2 error from ~5.4% to ~0.06%).
        let probsUp = emitBinary("mul", probs, scalars.pvPrescale, dims: [seq, totalK], stem: "\(p)_pu")
        let c2dScaled = emitMatmul(
            v2d, probsUp, trX: scalars.trFalse, trY: scalars.trTrue, dims: [hd, seq], stem: "\(p)_c2s")
        let c2d = emitBinary("mul", c2dScaled, scalars.pvUnscale, dims: [hd, seq], stem: "\(p)_c2")
        return emitOp(
            "expand_dims", dims: [1, hd, 1, seq], args: [("axes", scalars.sqAxes), ("x", c2d)], stem: "\(p)_c4")
    }

    private mutating func emitFFNBlock(prefix p: String, afterAttn: String) -> String {
        let ffnIn = emitRMSNorm(afterAttn, gain: constID["\(p)_fn"], channels: dim, stem: "\(p)_fn")
        let gate = emitConv(ffnIn, w: constID["\(p)_wg"]!, outC: ffn, groups: scalars.g1, stem: "\(p)_g")
        let up = emitConv(ffnIn, w: constID["\(p)_wu"]!, outC: ffn, groups: scalars.g1, stem: "\(p)_u")
        let act: String
        switch arch.activation {
            case .silu:
                let sig = emitOp("sigmoid", dims: [1, ffn, 1, seq], args: [("x", gate)], stem: "\(p)_sig")
                act = emitBinary("mul", gate, sig, dims: [1, ffn, 1, seq], stem: "\(p)_silu")
            case .gelu, .geluTanh:
                // Explicit FP16 tanh-GELU polynomial: avoids the macOS 27 ANE raw `gelu` bug where `gelu(0) == -0.000754`.
                let ffnDims = [1, ffn, 1, seq]
                let gSq = emitBinary("mul", gate, gate, dims: ffnDims, stem: "\(p)_g2")
                let gCube = emitBinary("mul", gSq, gate, dims: ffnDims, stem: "\(p)_g3")
                let gTerm = emitBinary("mul", gCube, scalars.geluCoeff, dims: ffnDims, stem: "\(p)_gc")
                let gSum = emitBinary("add", gate, gTerm, dims: ffnDims, stem: "\(p)_gs")
                let gArg = emitBinary("mul", gSum, scalars.geluSqrt2OverPi, dims: ffnDims, stem: "\(p)_ga")
                let gTanh = emitOp("tanh", dims: ffnDims, args: [("x", gArg)], stem: "\(p)_gtanh")
                let gOnePlus = emitBinary("add", scalars.geluOne, gTanh, dims: ffnDims, stem: "\(p)_g1p")
                let gHalfX = emitBinary("mul", gate, scalars.geluHalf, dims: ffnDims, stem: "\(p)_ghx")
                act = emitBinary("mul", gHalfX, gOnePlus, dims: ffnDims, stem: "\(p)_gelu")
        }
        let gated = emitBinary("mul", act, up, dims: [1, ffn, 1, seq], stem: "\(p)_gt")
        let down = emitConv(gated, w: constID["\(p)_wd"]!, outC: dim, groups: scalars.g1, stem: "\(p)_dn")
        return emitBinary("add", afterAttn, down, dims: [1, dim, 1, seq], stem: "\(p)_out")
    }

    mutating func emitOp(
        _ name: String, dims: [Int], args: [(String, String)], stem: String
    ) -> String {
        let out = emitter.symbols.temporary(stem)
        emitter.operation(name, result: out, dimensions: dims, arguments: args)
        return out
    }

    private mutating func emitLinear(
        _ x: String, weightKey: String, biasKey: String, outC: Int, stem: String
    ) -> String {
        let proj = emitConv(x, w: constID[weightKey]!, outC: outC, groups: scalars.g1, stem: stem)
        guard let b = constID[biasKey] else { return proj }
        return emitBinary("add", proj, b, dims: [1, outC, 1, seq], stem: "\(stem)_b")
    }

    mutating func emitConv(
        _ x: String, w: String, outC: Int, groups: String, stem: String
    ) -> String {
        emitOp(
            "conv", dims: [1, outC, 1, seq],
            args: [
                ("dilations", scalars.dilations), ("groups", groups), ("pad", scalars.padding),
                ("pad_type", scalars.padType), ("strides", scalars.strides), ("weight", w), ("x", x)
            ], stem: stem)
    }

    mutating func emitBinary(
        _ op: String, _ lhs: String, _ rhs: String, dims: [Int], stem: String
    ) -> String {
        emitOp(op, dims: dims, args: [("x", lhs), ("y", rhs)], stem: stem)
    }

    private mutating func emitMatmul(
        _ x: String, _ y: String, trX: String, trY: String, dims: [Int], stem: String
    ) -> String {
        emitOp("matmul", dims: dims, args: [("transpose_x", trX), ("transpose_y", trY), ("x", x), ("y", y)], stem: stem)
    }

    mutating func emitConcat(
        _ values: [String], axis: String, dims: [Int], stem: String
    ) -> String {
        emitOp(
            "concat", dims: dims,
            args: [
                ("axis", axis), ("interleave", scalars.interleaveFalse),
                ("values", "(\(values.joined(separator: ", ")))")
            ], stem: stem)
    }
}
