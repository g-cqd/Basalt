import Foundation

/// Configuration for a Vision Transformer (ViT / SigLIP / CLIP / Qwen2-VL / Gemma 3-4) multimodal
/// image encoder & projector (`mmproj`) loaded from GGUF (`clip.vision.*`) or safetensors metadata.
public struct VisionConfiguration: Sendable, Equatable {
    public enum ProjectorType: String, Sendable, Equatable {
        case mlp
        case linear
        case spatialMerge = "spatial_merge"
        case averagePool = "avg_pool"
    }

    public struct ImageNorm: Sendable, Equatable {
        public let mean: [Float]
        public let std: [Float]
        public init(mean: [Float] = [0.5, 0.5, 0.5], std: [Float] = [0.5, 0.5, 0.5]) {
            self.mean = mean
            self.std = std
        }
    }

    public let imageSize: Int
    public let patchSize: Int
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let layerCount: Int
    public let headCount: Int
    public let projectionDimension: Int
    public let normEpsilon: Float
    public let imageNorm: ImageNorm
    public let activation: ActivationFunction
    public let projectorType: ProjectorType
    public let spatialMergeSize: Int
    public let hasClassToken: Bool
    public let isIdeficsPixelShuffle: Bool

    public var imageMean: (Float, Float, Float) { (imageNorm.mean[0], imageNorm.mean[1], imageNorm.mean[2]) }
    public var imageStd: (Float, Float, Float) { (imageNorm.std[0], imageNorm.std[1], imageNorm.std[2]) }
    public var headDimension: Int { headCount > 0 ? hiddenSize / headCount : 0 }
    public var gridSize: Int { patchSize > 0 ? imageSize / patchSize : 0 }
    public var patchCount: Int { gridSize * gridSize }

    public init(
        imageSize: Int, patchSize: Int, hiddenSize: Int, intermediateSize: Int,
        layerCount: Int, headCount: Int, projectionDimension: Int,
        normEpsilon: Float = 1e-6, imageNorm: ImageNorm = ImageNorm(),
        activation: ActivationFunction = .geluTanh, projectorType: ProjectorType = .mlp,
        spatialMergeSize: Int = 1, hasClassToken: Bool = false, isIdeficsPixelShuffle: Bool = false
    ) {
        // @dl:accept -- standard memberwise value-type initializer
        (self.imageSize, self.patchSize) = (imageSize, patchSize)
        (self.hiddenSize, self.intermediateSize) = (hiddenSize, intermediateSize)
        (self.layerCount, self.headCount, self.projectionDimension) = (layerCount, headCount, projectionDimension)
        (self.normEpsilon, self.imageNorm, self.activation) = (normEpsilon, imageNorm, activation)
        (self.projectorType, self.spatialMergeSize, self.hasClassToken) = (
            projectorType, Swift.max(1, spatialMergeSize), hasClassToken
        )
        self.isIdeficsPixelShuffle = isIdeficsPixelShuffle
    }

    /// Extracts `VisionConfiguration` from a loaded GGUF `clip` projector `ModelWeights` bundle.
    public static func resolve(from weights: ModelWeights) throws(EngineError) -> Self {
        let meta = weights.metadata
        let imageSize = meta.int(["clip.vision.image_size", "vision_config.image_size"], default: 384)
        let patchSize = meta.int(["clip.vision.patch_size", "vision_config.patch_size"], default: 14)
        let arch = weights.architecture
        let hidden = meta.int(
            ["clip.vision.embedding_length", "vision_config.hidden_size"], default: arch.embeddingDimension)
        let ffn = meta.int(
            ["clip.vision.feed_forward_length", "vision_config.intermediate_size"], default: arch.feedForwardDimension)
        let layers = meta.int(["clip.vision.block_count", "vision_config.num_hidden_layers"], default: arch.layerCount)
        let heads = meta.int(
            ["clip.vision.attention.head_count", "vision_config.num_attention_heads"], default: arch.headCount)
        let projDim = meta.int(["clip.vision.projection_dim", "vision_config.projection_dim"], default: hidden)
        let eps = meta.float(
            ["clip.vision.attention.layer_norm_epsilon", "vision_config.layer_norm_eps"], default: arch.normEpsilon)
        let mean = readTriple(meta["clip.vision.image_mean"], default: (0.5, 0.5, 0.5))
        let std = readTriple(meta["clip.vision.image_std"], default: (0.5, 0.5, 0.5))
        let mergeSize = meta.int(
            ["clip.vision.spatial_merge_size", "clip.vision.projector.scale_factor"], default: 1)
        let projRaw = meta["clip.projector_type"]?.stringValue?.lowercased() ?? "mlp"
        let projType: ProjectorType
        if projRaw.contains("linear") || projRaw.contains("gemma") {
            projType = mergeSize > 1 ? .averagePool : .linear
        } else if projRaw.contains("merge") || projRaw.contains("idefics") || mergeSize > 1 {
            projType = .spatialMerge
        } else {
            projType = .mlp
        }
        let hasCls = weights.contains("v.class_embd")
        guard imageSize > 0, patchSize > 0, imageSize % patchSize == 0, hidden > 0, heads > 0,
            hidden % heads == 0
        else {
            throw EngineError.invalidShape(dimensions: [imageSize, patchSize, hidden, heads])
        }
        return VisionConfiguration(
            imageSize: imageSize, patchSize: patchSize, hiddenSize: hidden,
            intermediateSize: ffn, layerCount: layers, headCount: heads,
            projectionDimension: projDim, normEpsilon: eps,
            imageNorm: ImageNorm(mean: [mean.0, mean.1, mean.2], std: [std.0, std.1, std.2]),
            activation: weights.architecture.activation,
            projectorType: projType, spatialMergeSize: mergeSize, hasClassToken: hasCls,
            isIdeficsPixelShuffle: projRaw.contains("idefics"))
    }

    private static func readTriple(
        _ value: MetadataValue?, default fallback: (Float, Float, Float)
    ) -> (Float, Float, Float) {
        guard let arr = value?.arrayValue, arr.count >= 3,
            let a = arr[0].doubleValue, let b = arr[1].doubleValue, let c = arr[2].doubleValue
        else { return fallback }
        return (Float(a), Float(b), Float(c))
    }
}

/// Preprocessed RGB pixel grid ready for `VisionEncoder` (`[3, height, width]` planar CHW FP32,
/// normalized as `(pixel / 255.0 - mean) / std`).
public struct PreprocessedImage: Sendable {
    public let width: Int
    public let height: Int
    /// Planar CHW `[3 * height * width]` float32 buffer (`R` plane, then `G` plane, then `B` plane).
    public let planarRGB: [Float]

    public init(width: Int, height: Int, planarRGB: [Float]) throws(EngineError) {
        guard width > 0, height > 0, planarRGB.count == 3 * width * height else {
            throw EngineError.shapeMismatch(
                expected: [3 * width * height], actual: [planarRGB.count])
        }
        self.width = width
        self.height = height
        self.planarRGB = planarRGB
    }

    /// Builds a normalized `PreprocessedImage` from raw 8-bit interleaved RGB/RGBA bytes using
    /// bilinear resizing to `(targetWidth, targetHeight)` and `(pixel/255 - mean) / std` normalization.
    public static func fromRGBABytes(
        _ rgba: [UInt8],
        sourceWidth: Int,
        sourceHeight: Int,
        bytesPerPixel: Int = 4,
        targetWidth: Int,
        targetHeight: Int,
        mean: (Float, Float, Float) = (0.5, 0.5, 0.5),
        std: (Float, Float, Float) = (0.5, 0.5, 0.5)
    ) throws(EngineError) -> PreprocessedImage {
        guard sourceWidth > 0, sourceHeight > 0, targetWidth > 0, targetHeight > 0,
            bytesPerPixel == 3 || bytesPerPixel == 4,
            rgba.count >= sourceWidth * sourceHeight * bytesPerPixel
        else {
            throw EngineError.invalidShape(
                dimensions: [sourceWidth, sourceHeight, targetWidth, targetHeight])
        }
        let planeSize = targetWidth * targetHeight
        var planar = [Float](repeating: 0, count: 3 * planeSize)
        let inv255: Float = 1.0 / 255.0
        let scaleX = Float(sourceWidth) / Float(targetWidth)
        let scaleY = Float(sourceHeight) / Float(targetHeight)
        let means = [mean.0, mean.1, mean.2]
        let invStds = [1.0 / Swift.max(std.0, 1e-6), 1.0 / Swift.max(std.1, 1e-6), 1.0 / Swift.max(std.2, 1e-6)]

        func bilinearCoord(_ idx: Int, scale: Float, limit: Int) -> (Int, Int, Float) {
            let f = Swift.max(0, Swift.min(Float(limit - 1), (Float(idx) + 0.5) * scale - 0.5))
            let lo = Int(f)
            return (lo, Swift.min(lo + 1, limit - 1), f - Float(lo))
        }

        for ty in 0 ..< targetHeight {
            let (y0, y1, dy) = bilinearCoord(ty, scale: scaleY, limit: sourceHeight)
            for tx in 0 ..< targetWidth {
                let (x0, x1, dx) = bilinearCoord(tx, scale: scaleX, limit: sourceWidth)

                let i00 = (y0 * sourceWidth + x0) * bytesPerPixel
                let i10 = (y0 * sourceWidth + x1) * bytesPerPixel
                let i01 = (y1 * sourceWidth + x0) * bytesPerPixel
                let i11 = (y1 * sourceWidth + x1) * bytesPerPixel
                let w00 = (1 - dx) * (1 - dy)
                let w10 = dx * (1 - dy)
                let w01 = (1 - dx) * dy
                let w11 = dx * dy

                let dstIdx = ty * targetWidth + tx
                for c in 0 ..< 3 {
                    let v =
                        w00 * Float(rgba[i00 + c]) + w10 * Float(rgba[i10 + c])
                        + w01 * Float(rgba[i01 + c]) + w11 * Float(rgba[i11 + c])
                    planar[c * planeSize + dstIdx] = (v * inv255 - means[c]) * invStds[c]
                }
            }
        }
        return try PreprocessedImage(width: targetWidth, height: targetHeight, planarRGB: planar)
    }
}

/// A multimodal prompt segment: either a sequence of text token IDs or precomputed image embeddings
/// (`[embeddingDimension, imageTokenCount]` FP32) to be spliced directly into the transformer residual stream.
public enum MultimodalPromptSegment: Sendable {
    case tokens([Int])
    case embeddings(MutableTensor)
}
