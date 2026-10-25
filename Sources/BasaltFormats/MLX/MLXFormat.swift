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

        var entries: [String: Located] = [:]
        var order: [String] = []
        for (index, shardURL) in shardURLs.enumerated() {
            let shard = try SafetensorsFile(contentsOf: shardURL)
            for entry in shard.entries {
                // Which of two same-named tensors is the model's is not something order can decide.
                if let first = entries[entry.name] {
                    throw EngineError.malformedField(
                        "tensor \(entry.name) is in both \(shardURLs[first.shardIndex].lastPathComponent) "
                            + "and \(shardURL.lastPathComponent)")
                }
                entries[entry.name] = Located(entry: entry, shard: shard, shardIndex: index)
                order.append(entry.name)
            }
        }

        var placements: [TensorPlacement] = []
        placements.reserveCapacity(order.count)
        for name in order {
            // ".scales"/".biases" tensors are companion planes, not standalone tensors — surfacing them separately would let a caller apply a scale twice.
            if name.hasSuffix(".scales") || name.hasSuffix(".biases") { continue }
            guard let weight = entries[name], name.hasSuffix(".weight") else {
                if let other = entries[name] {
                    placements.append(try placement(for: other, quantisation: nil, planes: nil))
                }
                continue
            }
            let stem = name.dropLast("weight".count)
            let planes = try planes(
                weight: weight, scales: entries["\(stem)scales"], biases: entries["\(stem)biases"],
                shardNames: shardURLs.map(\.lastPathComponent))
            placements.append(try placement(for: weight, quantisation: config.quantisation, planes: planes))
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

    /// One tensor of a shard, and which shard that is.
    private struct Located {
        let entry: SafetensorsFile.Entry
        let shard: SafetensorsFile
        let shardIndex: Int
    }

    /// The scale and bias planes of a packed weight, with their declared shape for the size check in `placement`.
    private struct Companion {
        let planes: TensorPlacement.Planes
        let shape: [Int]
    }

    /// A tensor with one of the scale/bias planes and not the other is refused as malformed rather than half-decoded.
    ///
    /// A placement stores plane offsets relative to the weight's own file, so planes that sit in another shard cannot be
    /// represented and are refused by name instead of being read from the wrong bytes. (`mlx_lm` cuts shards by cumulative size
    /// over its tensors, so a cut between a weight and its scales is possible in a real export.) Header length equality, which an
    /// earlier version compared, is not file identity.
    private static func planes(
        weight: Located, scales: Located?, biases: Located?, shardNames: [String]
    ) throws(EngineError) -> Companion? {
        let name = weight.entry.name
        switch (scales, biases) {
            case (nil, nil): return nil
            case (let scales?, let biases?):
                for plane in [scales, biases] where plane.shardIndex != weight.shardIndex {
                    throw EngineError.unsupportedQuantisation(
                        "\(name) is in \(shardNames[weight.shardIndex]) but \(plane.entry.name) is in "
                            + "\(shardNames[plane.shardIndex]); a placement reads its planes from its own shard")
                }
                for plane in [scales, biases] where plane.entry.dtype != "F16" {
                    throw EngineError.unsupportedQuantisation(
                        "\(name): \(plane.entry.name) is \(plane.entry.dtype); the planes are read as fp16 halves")
                }
                guard scales.entry.byteCount == biases.entry.byteCount, scales.entry.shape == biases.entry.shape else {
                    throw EngineError.malformedField(
                        "\(name): scales are \(scales.entry.shape) in \(scales.entry.byteCount) bytes and biases "
                            + "\(biases.entry.shape) in \(biases.entry.byteCount)")
                }
                let expectedBytes = try QuantisationScheme.none(.float16)
                    .byteCount(
                        forElements: TensorShape(scales.entry.shape).elementCount)
                guard scales.entry.byteCount == expectedBytes else {
                    throw EngineError.malformedField(
                        "\(name): plane shape \(scales.entry.shape) needs \(expectedBytes) fp16 bytes each, "
                            + "but each plane has \(scales.entry.byteCount)")
                }
                // Odd plane offset is refused: GPU kernels read planes as typed halves, and a misaligned typed load is undefined behaviour.
                guard scales.entry.byteOffset % 2 == 0, biases.entry.byteOffset % 2 == 0 else {
                    throw EngineError.malformedField(
                        "\(name): a quantisation plane sits at an odd byte offset "
                            + "(\(scales.entry.byteOffset)/\(biases.entry.byteOffset)); the engine "
                            + "reads the planes as typed halves")
                }
                return Companion(
                    planes: TensorPlacement.Planes(
                        scaleOffset: scales.entry.byteOffset, biasOffset: biases.entry.byteOffset,
                        byteCount: scales.entry.byteCount),
                    shape: scales.entry.shape)
            default:
                throw EngineError.malformedField("\(name) has one quantisation plane, not two")
        }
    }

    private static func placement(
        for located: Located, quantisation: QuantisationScheme?, planes: Companion?
    ) throws(EngineError) -> TensorPlacement {
        let entry = located.entry
        // Safetensors is outermost-first; the engine is innermost-first.
        var dimensions = Array(entry.shape.reversed())
        let scheme: QuantisationScheme
        if let planes, let quantisation,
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
            try MLXPackedLayout.requireDecodable(bits: bits)
            guard !dimensions.isEmpty else {
                throw EngineError.invalidShape(dimensions: dimensions)
            }
            // A `U32` word holds `32 / bits` weights, so the contiguous extent in words is that many times smaller than in weights.
            dimensions[0] = try MLXPackedLayout.weightExtent(words: dimensions[0], bits: bits)
            // The planes are sized from the weight, never trusted: a short plane would be sliced past its end by a row read.
            let expected = try MLXPackedLayout.planeShape(
                leading: Array(entry.shape.dropLast()), weightExtent: dimensions[0], groupSize: groupSize)
            guard planes.shape == expected else {
                throw EngineError.malformedField(
                    "\(entry.name): scales and biases are \(planes.shape), a weight of \(dimensions[0]) at group "
                        + "size \(groupSize) needs \(expected)")
            }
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
            descriptor: descriptor, file: located.shard.file, baseOffset: located.shard.dataOffset,
            planes: planes?.planes)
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
