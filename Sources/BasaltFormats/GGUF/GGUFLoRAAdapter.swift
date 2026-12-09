public import BasaltCore
public import Foundation

/// Loads llama.cpp-compatible GGUF LoRA sidecar adapters (`*.lora_a` + `*.lora_b` tensors and `adapter.lora.alpha`
/// metadata) and merges low-rank weight deltas (`W' = W + (scale * alpha / rank) * (B @ A)`) into `ModelWeights`
/// as an in-memory overlay, leaving every untouched tensor zero-copy `mmap` and adding zero runtime decode overhead.
public struct GGUFLoRAAdapter: Sendable {
    public struct Pair: Sendable {
        public let targetName: String
        public let loraA: TensorView
        public let loraB: TensorView
        public let rank: Int
    }

    public let sourcePath: String
    public let alpha: Float?
    public let pairs: [String: Pair]

    /// Parses a GGUF LoRA sidecar file at `url`, pairing `<target>.lora_a` and `<target>.lora_b` tensors and
    /// validating rank/dimension agreement before any allocation.
    public static func load(at url: URL) throws(EngineError) -> GGUFLoRAAdapter {
        let file = try MappedFile(contentsOf: url)
        let layout = try GGUFFormat.layout(of: file, path: url.path)
        let alpha = layout.metadata["adapter.lora.alpha"]?.doubleValue.map(Float.init)

        var aTensors: [String: TensorView] = [:]
        var bTensors: [String: TensorView] = [:]
        for desc in layout.descriptors {
            let slice = try file.slice(offset: layout.dataOffset + desc.dataOffset, count: desc.byteCount)
            let view = try TensorView(descriptor: desc, bytes: slice)
            if desc.name.hasSuffix(".lora_a") {
                aTensors[String(desc.name.dropLast(".lora_a".count))] = view
            } else if desc.name.hasSuffix(".lora_b") {
                bTensors[String(desc.name.dropLast(".lora_b".count))] = view
            }
        }
        guard !aTensors.isEmpty, aTensors.count == bTensors.count else {
            throw EngineError.malformedField(
                "LoRA adapter \(url.lastPathComponent) has mismatched lora_a (\(aTensors.count)) / lora_b (\(bTensors.count)) counts"
            )
        }

        var pairs: [String: Pair] = [:]
        pairs.reserveCapacity(aTensors.count)
        for (target, aView) in aTensors {
            guard let bView = bTensors[target] else {
                throw EngineError.missingTensor(name: "\(target).lora_b")
            }
            let aDims = aView.shape.dimensions
            let bDims = bView.shape.dimensions
            guard aDims.count == 2, bDims.count == 2 else {
                throw EngineError.invalidShape(dimensions: aDims)
            }
            // GGUF stores [in, rank] for lora_a and [rank, out] for lora_b.
            let rank = aDims[1]
            guard rank > 0, bDims[0] == rank else {
                throw EngineError.shapeMismatch(expected: [rank, bDims[1]], actual: bDims)
            }
            pairs[target] = Pair(targetName: target, loraA: aView, loraB: bView, rank: rank)
        }
        return GGUFLoRAAdapter(sourcePath: url.path, alpha: alpha, pairs: pairs)
    }

    /// Merges this adapter's low-rank updates (`scale * (alpha / rank) * (B @ A)`) into `weights`, returning a new
    /// `ModelWeights` whose adapted tensors use the merged FP16/FP32 overlay and all other tensors stay file-mapped.
    public func apply(to weights: ModelWeights, scale: Float = 1.0) throws(EngineError) -> ModelWeights {
        guard scale != 0 else { return weights }
        var replacements: [String: TensorView] = [:]
        for (target, pair) in pairs where weights.contains(target) {
            let base = try weights.view(of: target)
            let dims = base.shape.dimensions
            let aDims = pair.loraA.shape.dimensions
            let bDims = pair.loraB.shape.dimensions
            guard dims.count == 2, dims[0] == aDims[0], dims[1] == bDims[1] else {
                throw EngineError.shapeMismatch(expected: [aDims[0], bDims[1]], actual: dims)
            }
            let inCols = dims[0]
            let outRows = dims[1]
            let rank = pair.rank
            let effectiveScale = scale * (alpha ?? Float(rank)) / Float(rank)

            var merged = try base.materialisedFloat32()
            let aVals = try pair.loraA.materialisedFloat32()
            let bVals = try pair.loraB.materialisedFloat32()

            // A is [inCols, rank] (rank rows of inCols); B is [rank, outRows] (outRows rows of rank).
            // Merged[row, col] += effectiveScale * sum_{k=0..<rank} B[row * rank + k] * A[k * inCols + col]
            for row in 0 ..< outRows {
                let bBase = row * rank
                let wBase = row * inCols
                for k in 0 ..< rank {
                    let coeff = effectiveScale * bVals[bBase + k]
                    if coeff == 0 { continue }
                    let aBase = k * inCols
                    for col in 0 ..< inCols {
                        merged[wBase + col] += coeff * aVals[aBase + col]
                    }
                }
            }

            let targetType: TensorDataType = base.quantisation == .none(.float32) ? .float32 : .float16
            let packedBytes: Data
            if targetType == .float32 {
                packedBytes = merged.withUnsafeBytes { raw in unsafe Data(raw) }
            } else {
                let halfs = merged.map(Float16.init)
                packedBytes = halfs.withUnsafeBytes { raw in unsafe Data(raw) }
            }
            let desc = try TensorDescriptor(
                name: target, shape: base.shape, quantisation: .none(targetType), dataOffset: 0)
            replacements[target] = try TensorView(descriptor: desc, bytes: packedBytes)
        }
        return weights.replacingTensors(replacements)
    }

    /// Parses a CLI `--lora` spec (`"path.gguf"` or `"path.gguf:0.8"`).
    public static func parseSpec(_ raw: String) -> (url: URL, scale: Float) {
        if let colon = raw.lastIndex(of: ":"),
            let scale = Float(raw[raw.index(after: colon)...])
        {
            return (URL(fileURLWithPath: String(raw[..<colon])), scale)
        }
        return (URL(fileURLWithPath: raw), 1.0)
    }
}
