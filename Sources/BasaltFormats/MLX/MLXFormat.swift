public import BasaltCore
public import Foundation

/// MLX packs quantised weights low-order-first into `uint32` words and keeps each tensor's scales/biases as separate sibling tensors rather than inside the block — opposite of GGUF on both counts.
public enum MLXFormat: ModelFormat {
    public static let formatIdentifier = "mlx"

    public static func canLoad(at url: URL) -> Bool {
        var isDirectory: ObjCBool = false
        guard unsafe FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory),
            isDirectory.boolValue
        else { return false }
        let config = url.appendingPathComponent("config.json")
        guard FileManager.default.fileExists(atPath: config.path) else { return false }
        return !shards(in: url).isEmpty
    }

    public static func load(at url: URL) throws(EngineError) -> ModelWeights {
        let config = try MLXConfiguration(directory: url)
        let shardURLs = shards(in: url)
        guard !shardURLs.isEmpty else { throw EngineError.unrecognisedFormat(path: url.path) }

        var entries: [String: (SafetensorsFile.Entry, SafetensorsFile)] = [:]
        var order: [String] = []
        for shardURL in shardURLs {
            let shard = try SafetensorsFile(contentsOf: shardURL)
            for entry in shard.entries {
                entries[entry.name] = (entry, shard)
                order.append(entry.name)
            }
        }

        var placements: [TensorPlacement] = []
        placements.reserveCapacity(order.count)
        for name in order {
            // ".scales"/".biases" tensors are companion planes, not standalone tensors — surfacing them separately would let a caller apply a scale twice.
            if name.hasSuffix(".scales") || name.hasSuffix(".biases") { continue }
            guard let (entry, shard) = entries[name], name.hasSuffix(".weight") else {
                if let (entry, shard) = entries[name] {
                    placements.append(
                        try placement(
                            for: entry, in: shard, quantisation: nil, planes: nil))
                }
                continue
            }
            let stem = name.dropLast("weight".count)
            let scales = entries["\(stem)scales"]
            let biases = entries["\(stem)biases"]
            placements.append(
                try placement(
                    for: entry, in: shard, quantisation: config.quantisation,
                    planes: try planes(weight: entry, scales: scales, biases: biases, name: name)))
        }

        var metadata = config.metadata
        MLXTokenizerConfiguration(directory: url)?.contribute(to: &metadata)

        return ModelWeights(
            format: formatIdentifier,
            sourcePath: url.path,
            architecture: try config.architecture(),
            tokenizer: tokenizer(in: url),
            metadata: metadata,
            placements: placements)
    }

    /// A tensor with one of the scale/bias planes and not the other is refused as malformed rather than half-decoded.
    private static func planes(
        weight: SafetensorsFile.Entry,
        scales: (SafetensorsFile.Entry, SafetensorsFile)?,
        biases: (SafetensorsFile.Entry, SafetensorsFile)?,
        name: String
    ) throws(EngineError) -> TensorPlacement.Planes? {
        switch (scales, biases) {
            case (nil, nil): return nil
            case (let scales?, let biases?):
                guard scales.0.byteCount == biases.0.byteCount else {
                    throw EngineError.malformedField(
                        "\(name): scales are \(scales.0.byteCount) bytes and biases "
                            + "\(biases.0.byteCount)")
                }
                guard scales.1.dataOffset == biases.1.dataOffset else {
                    throw EngineError.malformedField("\(name): planes span two shards")
                }
                // Odd plane offset is refused: GPU kernels read planes as typed halves, and a misaligned typed load is undefined behaviour.
                guard scales.0.byteOffset % 2 == 0, biases.0.byteOffset % 2 == 0 else {
                    throw EngineError.malformedField(
                        "\(name): a quantisation plane sits at an odd byte offset "
                            + "(\(scales.0.byteOffset)/\(biases.0.byteOffset)); the engine "
                            + "reads the planes as typed halves")
                }
                return TensorPlacement.Planes(
                    scaleOffset: scales.0.byteOffset, biasOffset: biases.0.byteOffset,
                    byteCount: scales.0.byteCount)
            default:
                throw EngineError.malformedField("\(name) has one quantisation plane, not two")
        }
    }

    private static func placement(
        for entry: SafetensorsFile.Entry, in shard: SafetensorsFile,
        quantisation: QuantisationScheme?, planes: TensorPlacement.Planes?
    ) throws(EngineError) -> TensorPlacement {
        // Safetensors is outermost-first; the engine is innermost-first.
        var dimensions = Array(entry.shape.reversed())
        let scheme: QuantisationScheme
        if planes != nil, let quantisation,
            case .mlxAffine(let bits, let groupSize) = quantisation
        {
            guard entry.dtype == "U32" else {
                throw EngineError.malformedField(
                    "\(entry.name) has scales but dtype \(entry.dtype), not U32")
            }
            // Refused unless a power of two >=8: mlx only quantises at 32/64/128, but a hand-written value would decode against the wrong scales and produce fluent-but-wrong text.
            guard groupSize >= 8, groupSize.nonzeroBitCount == 1 else {
                throw EngineError.unsupportedQuantisation(
                    "MLX affine group size \(groupSize); the engine requires a power of two")
            }
            // A `U32` word holds `32 / bits` weights, so the contiguous extent in words is that many times smaller than in weights.
            guard !dimensions.isEmpty else {
                throw EngineError.invalidShape(dimensions: dimensions)
            }
            dimensions[0] *= 32 / bits
            scheme = quantisation
        } else {
            guard let type = SafetensorsFile.dataType(for: entry.dtype) else {
                throw EngineError.unsupportedQuantisation("safetensors dtype \(entry.dtype)")
            }
            scheme = .none(type)
        }
        let descriptor = try TensorDescriptor(
            name: entry.name, shape: try TensorShape(dimensions), quantisation: scheme,
            dataOffset: entry.byteOffset)
        guard descriptor.byteCount == entry.byteCount else {
            throw EngineError.shapeMismatch(
                expected: [descriptor.byteCount], actual: [entry.byteCount])
        }
        return TensorPlacement(
            descriptor: descriptor, file: shard.file, baseOffset: shard.dataOffset,
            planes: planes)
    }

    static func shards(in directory: URL) -> [URL] {
        let contents =
            (try? FileManager.default.contentsOfDirectory(
                at: directory, includingPropertiesForKeys: nil)) ?? []
        return contents.filter { $0.pathExtension == "safetensors" }
            .sorted {
                $0.lastPathComponent < $1.lastPathComponent
            }
    }

    private static func tokenizer(in directory: URL) -> TokenizerReference {
        let path = directory.appendingPathComponent("tokenizer.json")
        guard FileManager.default.fileExists(atPath: path.path) else { return .absent }
        return .sidecarFile(path: path.path)
    }
}
