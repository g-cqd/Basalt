import Foundation
import BasaltCore

/// Reads an MLX model directory — `config.json` plus one or more
/// `.safetensors` shards — into the same ``ModelWeights`` a GGUF file produces.
///
/// The two formats disagree about almost everything and the runtime sees none
/// of it. MLX names its hyperparameters the Hugging Face way, states shapes
/// outermost-first, packs 4-bit weights low-order-first into `uint32` words,
/// and keeps each tensor's scales and biases in *separate sibling tensors*
/// rather than inside the block. GGUF does the opposite on every count. The
/// only thing that reaches the transformer is a set of named tensors with
/// shapes and packings.
///
/// One number is worth stating because it is the whole reason to care: MLX
/// 4-bit at `group_size` 64 stores four bits per weight plus one fp16 scale and
/// one fp16 bias per 64 weights, which is exactly 4.5 bits per weight — the
/// same true rate as GGUF's `Q4_0`, despite arriving at it by a completely
/// different route.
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

        // Every shard's header is parsed first so that the quantised triples can
        // be assembled across shards. A large model splits at arbitrary
        // boundaries, and nothing guarantees a weight and its scales landed in
        // the same file.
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
            // Scale and bias planes are not tensors in their own right: they
            // belong to the weight they accompany, and surfacing them
            // separately would let a caller multiply by a scale twice.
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

        // `config.json` first, then whatever `tokenizer_config.json` says about
        // framing a conversation. The second is additive and namespaced, so a
        // key the architecture depends on cannot be overwritten by one.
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

    /// Locates a quantised tensor's scale and bias planes.
    ///
    /// - Returns: `nil` when the tensor is not quantised, i.e. has neither
    ///   plane. A tensor with one plane and not the other is a malformed
    ///   export and is refused rather than half-decoded.
    /// - Throws: ``EngineError/malformedField(_:)`` for a half-quantised
    ///   tensor, for planes of unequal length, or for planes in a different
    ///   shard from their weights — the last is legal in principle and does not
    ///   occur in practice, and guessing at it would be untested code on a path
    ///   nothing exercises.
    /// - Complexity: O(1).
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
            // The GPU kernels read both planes as typed halves, and a
            // misaligned typed load is undefined behaviour — so an odd plane
            // offset is refused here, at the one point that knows it, rather
            // than dereferenced. The data-section guard in
            // ``SafetensorsFile`` makes this unreachable for any file whose
            // tensors all have even byte sizes; this covers the file that
            // slips an odd-length tensor in front of a plane.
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

    /// Builds one tensor's placement, converting shape and packing.
    ///
    /// - Complexity: O(1).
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
            // Refused here so the kernels may index scale groups by shift: mlx
            // itself only quantises at power-of-two group sizes (32, 64, 128),
            // but `config.json` is just JSON, and a hand-written 48 would not
            // fail downstream — it would decode against the wrong scales and
            // produce fluent text. `>= 8` because a group must hold at least
            // one packed word of weights at every bit width the engine accepts.
            guard groupSize >= 8, groupSize.nonzeroBitCount == 1 else {
                throw EngineError.unsupportedQuantisation(
                    "MLX affine group size \(groupSize); the engine requires a power of two")
            }
            // A `U32` word holds `32 / bits` weights, so the contiguous extent
            // in words is that many times smaller than in weights.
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

    /// Every `.safetensors` file in the directory, in a stable order.
    static func shards(in directory: URL) -> [URL] {
        let contents =
            (try? FileManager.default.contentsOfDirectory(
                at: directory, includingPropertiesForKeys: nil)) ?? []
        return contents.filter { $0.pathExtension == "safetensors" }.sorted {
            $0.lastPathComponent < $1.lastPathComponent
        }
    }

    /// MLX ships the Hugging Face tokenizer alongside the weights.
    ///
    /// The reference names `tokenizer.json`, which is the vocabulary. The rest
    /// of what a tokenizer needs — the chat template, the special-token names,
    /// whether a sequence begins with BOS — is in siblings of that file, and
    /// the scalar parts of it are lifted onto ``ModelWeights/metadata`` by
    /// ``MLXTokenizerConfiguration`` so that a caller can read them without
    /// reopening anything.
    private static func tokenizer(in directory: URL) -> TokenizerReference {
        let path = directory.appendingPathComponent("tokenizer.json")
        guard FileManager.default.fileExists(atPath: path.path) else { return .absent }
        return .sidecarFile(path: path.path)
    }
}
