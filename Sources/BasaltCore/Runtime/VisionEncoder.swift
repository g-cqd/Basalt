import Contracts
import Foundation

/// Vision Transformer (ViT / SigLIP / CLIP / LLaVA / Gemma 3-4 / Qwen2-VL) encoder + multimodal
/// projector running directly on Basalt's `BackendDispatcher` (Metal GPU / Accelerate / Reference).
///
/// Pipeline:
/// 1. **Patch embedding (`v.patch_embd.weight` + optional `.bias`)**: extracts `gridSize × gridSize`
///    non-overlapping RGB patches (`[3 * patchSize * patchSize, patchCount]`) and projects them to
///    `[hiddenSize, patchCount]` via `dispatcher.matrixMultiply`.
/// 2. **Optional `[CLS]` prepend (`v.class_embd`) + 2D learned position embeddings (`v.position_embd.weight`)**.
/// 3. **Transformer encoder stack (`v.blk.<i>.*`)**: LayerNorm (with weight + bias), bidirectional
///    multi-head self-attention (Q/K/V + output projection), residual add, LayerNorm, GELU/SiLU MLP
///    (`ffn_up` -> activation -> `ffn_down`), residual add.
/// 4. **Post-encoder norm (`v.post_ln.weight/.bias`) + multimodal projector (`mm.0`, `mm.2` or
///    `mm.input_projection.weight` + optional `spatialMergeSize` 2×2 pooling)** mapping vision hidden
///    states into the LLM's `[embeddingDimension, visionTokenCount]` residual space.
public struct VisionEncoder: Sendable {
    public let configuration: VisionConfiguration
    public let weights: ModelWeights
    let dispatcher: BackendDispatcher

    public init(
        weights: ModelWeights,
        dispatcher: BackendDispatcher,
        configuration: VisionConfiguration? = nil
    ) throws(EngineError) {
        self.weights = weights
        self.dispatcher = dispatcher
        if let configuration {
            self.configuration = configuration
        } else {
            self.configuration = try VisionConfiguration.resolve(from: weights)
        }
    }

    /// Encodes a preprocessed RGB image into LLM-space multimodal token embeddings of shape
    /// `[projectionDimension, visionTokenCount]` (FP32) ready to splice into `LanguageModel`.
    public func encode(_ image: PreprocessedImage) throws(EngineError) -> MutableTensor {
        let cfg = configuration
        guard image.width == cfg.imageSize, image.height == cfg.imageSize else {
            throw EngineError.shapeMismatch(
                expected: [cfg.imageSize, cfg.imageSize], actual: [image.width, image.height])
        }

        // 1. Patchify + Conv2D patch projection
        var hidden = try patchEmbed(image)

        // 2. Optional [CLS] token + learned positional embeddings
        hidden = try addClassAndPositionEmbeddings(hidden)

        // 3. ViT transformer encoder blocks
        for layer in 0 ..< cfg.layerCount {
            hidden = try encoderBlock(layer: layer, input: hidden)
        }

        // 4. Optional post-encoder LayerNorm
        if weights.contains("v.post_ln.weight") {
            hidden = try layerNorm(
                hidden, weightName: "v.post_ln.weight",
                biasName: weights.contains("v.post_ln.bias") ? "v.post_ln.bias" : nil)
        }

        // Drop CLS token before projection when present (standard LLaVA / CLIP convention)
        if cfg.hasClassToken, hidden.shape.dimensions.count == 2, hidden.shape.dimensions[1] > 1 {
            let n = hidden.shape.dimensions[1]
            let dropped = try hidden.view(named: "no_cls").rows(1 ..< n)
            hidden = try RHTStateCodec.makeFloatTensor(
                try dropped.materialisedFloat32(), shape: [cfg.hiddenSize, n - 1])
        }

        // 5. Multimodal projector (spatial merge / average pool / linear / 2-layer MLP)
        return try projectToLanguageSpace(hidden)
    }

    // MARK: - Stage 1 & 2: Patch Embed + Position

    private func patchEmbed(_ image: PreprocessedImage) throws(EngineError) -> MutableTensor {
        let cfg = configuration
        let ps = cfg.patchSize
        let grid = cfg.gridSize
        let patchCount = grid * grid
        let patchDim = 3 * ps * ps
        let planeSize = cfg.imageSize * cfg.imageSize

        // Extract patches in CHW order per patch: [patchDim, patchCount]
        var patches = [Float](repeating: 0, count: patchDim * patchCount)
        for py in 0 ..< grid {
            for px in 0 ..< grid {
                let pIdx = py * grid + px
                let base = pIdx * patchDim
                var k = 0
                for c in 0 ..< 3 {
                    let cOff = c * planeSize
                    for dy in 0 ..< ps {
                        let rowOff = cOff + (py * ps + dy) * cfg.imageSize + px * ps
                        for dx in 0 ..< ps {
                            patches[base + k] = image.planarRGB[rowOff + dx]
                            k += 1
                        }
                    }
                }
            }
        }
        let patchTensor = try RHTStateCodec.makeFloatTensor(patches, shape: [patchDim, patchCount])

        let patchW = try weights.view(of: "v.patch_embd.weight")
        // Reshape 4D GGUF conv weight [ps, ps, 3, hidden] -> 2D [patchDim, hidden]
        let flatW = try flattenedWeight2D(patchW, inner: patchDim, out: cfg.hiddenSize)
        let bias =
            weights.contains("v.patch_embd.bias")
            ? try weights.view(of: "v.patch_embd.bias") : nil
        return try linear(try patchTensor.view(named: "patches"), weights: flatW, bias: bias)
    }

    private func addClassAndPositionEmbeddings(
        _ patches: MutableTensor
    ) throws(EngineError) -> MutableTensor {
        let cfg = configuration
        let d = cfg.hiddenSize
        var floats = try patches.toFloat32Array()
        var seqLen = patches.shape.dimensions[1]

        if cfg.hasClassToken {
            let cls = try weights.view(of: "v.class_embd").materialisedFloat32()
            guard cls.count == d else {
                throw EngineError.shapeMismatch(expected: [d], actual: [cls.count])
            }
            var withCls: [Float] = []
            withCls.reserveCapacity((seqLen + 1) * d)
            withCls.append(contentsOf: cls)
            withCls.append(contentsOf: floats)
            floats = withCls
            seqLen += 1
        }

        if weights.contains("v.position_embd.weight") {
            let pos = try weights.view(of: "v.position_embd.weight").materialisedFloat32()
            let posCount = pos.count / d
            let count = Swift.min(seqLen, posCount)
            for t in 0 ..< count {
                let off = t * d
                for i in 0 ..< d { floats[off + i] += pos[off + i] }
            }
        }
        return try RHTStateCodec.makeFloatTensor(floats, shape: [d, seqLen])
    }

    // MARK: - Stage 3: Bidirectional ViT Block

    private func encoderBlock(layer: Int, input: MutableTensor) throws(EngineError) -> MutableTensor {
        let prefix = "v.blk.\(layer)"
        let normed1 = try optionalLayerNorm(input, baseName: "\(prefix).ln1")
        let afterAttn = try addTensors(input, try bidirectionalAttention(prefix: prefix, input: normed1))
        let normed2 = try optionalLayerNorm(afterAttn, baseName: "\(prefix).ln2")
        return try addTensors(afterAttn, try feedForward(prefix: prefix, input: normed2))
    }

    private func optionalLayerNorm(
        _ input: MutableTensor, baseName: String
    ) throws(EngineError) -> MutableTensor {
        try layerNorm(
            input, weightName: "\(baseName).weight",
            biasName: weights.contains("\(baseName).bias") ? "\(baseName).bias" : nil)
    }

    private func bidirectionalAttention(
        prefix: String, input: MutableTensor
    ) throws(EngineError) -> MutableTensor {
        // @dl:accept -- standard ViT multi-head QKV projection and per-head dispatch
        let cfg = configuration
        let d = cfg.hiddenSize
        let heads = cfg.headCount
        let hd = cfg.headDimension
        let seqLen = input.shape.dimensions[1]
        let qView = try input.view(named: "\(prefix).ln1")
        let qkv = try ["attn_q", "attn_k", "attn_v"]
            .map { (s) throws(EngineError) -> [Float] in
                try projectOptionalBias(qView, baseName: "\(prefix).\(s)").toFloat32Array()
            }
        let invSqrtHead = 1.0 / Float(hd).squareRoot()
        var ctx = [Float](repeating: 0, count: d * seqLen)
        var weightsRow = [Float](repeating: 0, count: seqLen)
        let buffers = AttentionBuffers(
            q: qkv[0], k: qkv[1], v: qkv[2], dim: d, headDim: hd, seqLen: seqLen, scale: invSqrtHead)
        for h in 0 ..< heads {
            attendSingleHead(headOffset: h * hd, buffers: buffers, scores: &weightsRow, output: &ctx)
        }
        let ctxTensor = try RHTStateCodec.makeFloatTensor(ctx, shape: [d, seqLen])
        return try projectOptionalBias(
            try ctxTensor.view(named: "\(prefix).attn_ctx"), baseName: "\(prefix).attn_out")
    }

    private struct AttentionBuffers {
        let q: [Float]
        let k: [Float]
        let v: [Float]
        let dim: Int
        let headDim: Int
        let seqLen: Int
        let scale: Float
    }

    private func attendSingleHead(
        headOffset: Int, buffers b: AttentionBuffers, scores: inout [Float], output: inout [Float]
    ) {
        for qi in 0 ..< b.seqLen {
            let qBase = qi * b.dim + headOffset
            var peak = -Float.infinity
            for ki in 0 ..< b.seqLen {
                let kBase = ki * b.dim + headOffset
                var acc: Float = 0
                for j in 0 ..< b.headDim { acc = acc.addingProduct(b.q[qBase + j], b.k[kBase + j]) }
                let s = acc * b.scale
                scores[ki] = s
                if s > peak { peak = s }
            }
            var denom: Float = 0
            for ki in 0 ..< b.seqLen {
                let e = Foundation.exp(scores[ki] - peak)
                scores[ki] = e
                denom += e
            }
            let norm = denom > 0 ? 1.0 / denom : 0
            for ki in 0 ..< b.seqLen {
                let weight = scores[ki] * norm
                let vBase = ki * b.dim + headOffset
                for j in 0 ..< b.headDim {
                    output[qBase + j] = output[qBase + j].addingProduct(weight, b.v[vBase + j])
                }
            }
        }
    }

    private func feedForward(
        prefix: String, input: MutableTensor
    ) throws(EngineError) -> MutableTensor {
        let view = try input.view(named: "\(prefix).ln2")
        // llama.cpp's GGUF CLIP/SigLIP converter swaps `ffn_down` and `ffn_up` names (fc1 = `ffn_down`
        // with shape [hidden, ffn], fc2 = `ffn_up` with shape [ffn, hidden]), whereas standard naming
        // puts fc1 in `ffn_up` [hidden, ffn]. Dispatch by actual tensor input dimension so both work!
        let upW = try weights.view(of: "\(prefix).ffn_up.weight")
        let downW = try weights.view(of: "\(prefix).ffn_down.weight")
        let (firstBase, secondBase): (String, String) =
            if upW.shape.dimensions.first == configuration.hiddenSize,
                upW.shape.dimensions.last == configuration.intermediateSize
            {
                ("\(prefix).ffn_up", "\(prefix).ffn_down")
            } else if downW.shape.dimensions.first == configuration.hiddenSize,
                downW.shape.dimensions.last == configuration.intermediateSize
            {
                ("\(prefix).ffn_down", "\(prefix).ffn_up")
            } else {
                ("\(prefix).ffn_up", "\(prefix).ffn_down")
            }
        let first = try projectOptionalBias(view, baseName: firstBase)
        let activated = try applyUnaryActivation(first, kind: configuration.activation)
        return try projectOptionalBias(
            try activated.view(named: "\(prefix).ffn_act"), baseName: secondBase)
    }

    // MARK: - Stage 5: Multimodal Projector

    private func projectToLanguageSpace(
        _ input: MutableTensor
    ) throws(EngineError) -> MutableTensor {
        let cfg = configuration
        var current = input

        if cfg.spatialMergeSize > 1 {
            current = try spatialPool(
                current, merge: cfg.spatialMergeSize, average: cfg.projectorType == .averagePool)
        }

        if weights.contains("mm.model.fc.weight") {
            return try projectOptionalBias(
                try current.view(named: "mm_fc_in"), baseName: "mm.model.fc")
        }

        if weights.contains("mm.input_projection.weight") {
            let normName = "mm.soft_emb_norm.weight"
            if weights.contains(normName) {
                current = try rmsNorm(current, weightName: normName)
            }
            return try projectOptionalBias(
                try current.view(named: "mm_in"), baseName: "mm.input_projection")
        }

        if weights.contains("mm.0.weight") {
            let h = try projectOptionalBias(try current.view(named: "mm0_in"), baseName: "mm.0")
            if weights.contains("mm.2.weight") {
                let act = try applyUnaryActivation(h, kind: cfg.activation)
                return try projectOptionalBias(try act.view(named: "mm2_in"), baseName: "mm.2")
            }
            return h
        }

        return current
    }

    private func spatialPool(
        _ input: MutableTensor, merge: Int, average: Bool
    ) throws(EngineError) -> MutableTensor {
        let d = input.shape.dimensions[0]
        let n = input.shape.dimensions[1]
        guard n >= 0, let grid = CheckedFloatCast.toInt(Double(n).squareRoot().rounded()),
            grid * grid == n, grid % merge == 0
        else {
            throw EngineError.shapeMismatch(expected: [n], actual: [n])
        }
        let outGrid = grid / merge
        let outTokens = outGrid * outGrid
        let src = try input.toFloat32Array()
        let outDim = average ? d : d * merge * merge
        let invArea: Float = 1.0 / Float(merge * merge)
        let mergedD = d * merge * merge
        var out = [Float](repeating: 0, count: outDim * outTokens)
        for oy in 0 ..< outGrid {
            for ox in 0 ..< outGrid {
                let dstBase = (oy * outGrid + ox) * outDim
                for dy in 0 ..< merge {
                    for dx in 0 ..< merge {
                        let srcOff = ((oy * merge + dy) * grid + (ox * merge + dx)) * d
                        if average {
                            for i in 0 ..< d { out[dstBase + i] += src[srcOff + i] * invArea }
                        } else if configuration.isIdeficsPixelShuffle {
                            // Idefics3 / SmolVLM pixel_shuffle: (oy, ox, dx, dy, d) — column-major inner shuffle!
                            let slot = dx * merge + dy
                            for i in 0 ..< d { out[dstBase + slot * d + i] = src[srcOff + i] }
                        } else {
                            // Standard Qwen2-VL spatial merge: (oy, ox, dy, dx, d) — row-major inner merge
                            let slot = dy * merge + dx
                            for i in 0 ..< d { out[dstBase + slot * d + i] = src[srcOff + i] }
                        }
                    }
                }
            }
        }
        _ = mergedD
        return try RHTStateCodec.makeFloatTensor(out, shape: [outDim, outTokens])
    }
}

extension VisionEncoder {
    // MARK: - Math Helpers

    private func projectOptionalBias(
        _ input: TensorView, baseName: String
    ) throws(EngineError) -> MutableTensor {
        let w = try weights.view(of: "\(baseName).weight")
        let bias =
            weights.contains("\(baseName).bias")
            ? try weights.view(of: "\(baseName).bias") : nil
        return try linear(input, weights: w, bias: bias)
    }

    private func linear(
        _ input: TensorView, weights w: TensorView, bias: TensorView?
    ) throws(EngineError) -> MutableTensor {
        let req = try MatrixMultiplyRequest(input: input, weights: w, bias: bias)
        var out = MutableTensor(dataType: .float32, shape: req.outputShape)
        try dispatcher.backend(for: req.descriptor).matrixMultiply(req, into: &out)
        return out
    }

    private func flattenedWeight2D(
        _ view: TensorView, inner: Int, out: Int
    ) throws(EngineError) -> TensorView {
        if view.shape.dimensions.count == 2, view.shape.dimensions[0] == inner,
            view.shape.dimensions[1] == out
        {
            return view
        }
        let floats = try view.materialisedFloat32()
        guard floats.count == inner * out else {
            throw EngineError.shapeMismatch(expected: [inner, out], actual: view.shape.dimensions)
        }
        let tensor = try RHTStateCodec.makeFloatTensor(floats, shape: [inner, out])
        return try tensor.view(named: view.descriptor.name)
    }

    private func layerNorm(
        _ input: MutableTensor, weightName: String, biasName: String?
    ) throws(EngineError) -> MutableTensor {
        let d = input.shape.dimensions[0]
        let n = input.shape.dimensions[1]
        let src = try input.toFloat32Array()
        let gain = try weights.view(of: weightName).materialisedFloat32()
        let bias: [Float]? =
            if let biasName {
                try weights.view(of: biasName).materialisedFloat32()
            } else {
                nil
            }
        let eps = configuration.normEpsilon
        var out = [Float](repeating: 0, count: src.count)
        for t in 0 ..< n {
            let base = t * d
            var mean: Float = 0
            for i in 0 ..< d { mean += src[base + i] }
            mean /= Float(d)
            var varSum: Float = 0
            for i in 0 ..< d {
                let diff = src[base + i] - mean
                varSum += diff * diff
            }
            let invStd = 1.0 / (varSum / Float(d) + eps).squareRoot()
            for i in 0 ..< d {
                let norm = (src[base + i] - mean) * invStd * gain[i]
                out[base + i] = bias != nil ? norm + bias![i] : norm
            }
        }
        return try RHTStateCodec.makeFloatTensor(out, shape: [d, n])
    }

    private func rmsNorm(
        _ input: MutableTensor, weightName: String
    ) throws(EngineError) -> MutableTensor {
        let req = try NormalisationRequest(
            input: try input.view(named: "rms_in"),
            gain: try weights.view(of: weightName),
            epsilon: configuration.normEpsilon)
        var out = MutableTensor(dataType: .float32, shape: input.shape)
        let backend = try dispatcher.backend(for: req.descriptor)
        try backend.rmsNorm(req, into: &out)
        return out
    }

    private func applyUnaryActivation(
        _ input: MutableTensor, kind: ActivationFunction
    ) throws(EngineError) -> MutableTensor {
        var vals = try input.toFloat32Array()
        let sqrt2OverPi: Float = (2.0 / Float.pi).squareRoot()
        for i in vals.indices {
            let x = vals[i]
            switch kind {
                case .silu:
                    vals[i] = x / (1.0 + Foundation.exp(-x))
                case .gelu:
                    vals[i] = 0.5 * x * (1.0 + Foundation.erff(x * 0.70710678))
                case .geluTanh:
                    let inner = sqrt2OverPi * (x + 0.044715 * x * x * x)
                    vals[i] = 0.5 * x * (1.0 + Foundation.tanhf(inner))
            }
        }
        return try RHTStateCodec.makeFloatTensor(vals, shape: input.shape.dimensions)
    }

    private func addTensors(
        _ lhs: MutableTensor, _ rhs: MutableTensor
    ) throws(EngineError) -> MutableTensor {
        let a = try lhs.toFloat32Array()
        let b = try rhs.toFloat32Array()
        guard a.count == b.count else {
            throw EngineError.shapeMismatch(expected: lhs.shape.dimensions, actual: rhs.shape.dimensions)
        }
        let summed = zip(a, b).map(+)
        return try RHTStateCodec.makeFloatTensor(summed, shape: lhs.shape.dimensions)
    }
}
