import Foundation
import BasaltCore

/// An MLX model's `config.json`, decoded into named fields.
///
/// A strict `Decodable` rather than a dictionary of `Any`: every key the
/// runtime depends on is a stored property with a type, so a config that
/// spells `num_key_value_heads` as a string fails at the boundary with the key
/// named, instead of surfacing as a `nil` head count somewhere inside
/// attention. Keys MLX does not always write are optional and have a stated
/// fallback; keys the transformer cannot be built without are not optional.
///
/// The file is Hugging Face's `config.json` with an MLX `quantization` object
/// bolted on, so it is decoded as such.
struct MLXConfiguration: Sendable {
    /// The strict shape of the file.
    private struct Payload: Decodable, Sendable {
        let model_type: String
        let hidden_size: Int
        let num_hidden_layers: Int
        let num_attention_heads: Int
        let num_key_value_heads: Int?
        let head_dim: Int?
        let intermediate_size: Int?
        let vocab_size: Int?
        let max_position_embeddings: Int?
        let rms_norm_eps: Double?
        let rope_theta: Double?
        let hidden_act: String?
        let tie_word_embeddings: Bool?
        let quantization: Quantisation?
        /// Mixture-of-experts routing, when the checkpoint has it.
        let num_local_experts: Int?
        let num_experts_per_tok: Int?
        let moe_intermediate_size: Int?
        /// How the model stretches RoPE to reach past its training context.
        let rope_scaling: RopeScaling?

        struct Quantisation: Decodable, Sendable {
            let bits: Int
            let group_size: Int
        }

        /// Hugging Face's `rope_scaling` object.
        ///
        /// Typed rather than left to ``flatten(_:)``, which collapses a nested
        /// object to its sorted values and so loses the key names. Losing them
        /// matters more here than anywhere else in the file: `factor`,
        /// `low_freq_factor` and `high_freq_factor` are all floats, so a
        /// positional reading of the flattened array cannot tell them apart, and
        /// swapping two of them produces a model that is fluent and has lost its
        /// sense of distance. The runtime refuses to guess; this is how the keys
        /// reach it.
        struct RopeScaling: Decodable, Sendable {
            let rope_type: String?
            let type: String?
            let factor: Double?
            let low_freq_factor: Double?
            let high_freq_factor: Double?
            let original_max_position_embeddings: Int?
        }
    }

    private let payload: Payload

    /// The raw file, preserved so nothing the runtime does not model is lost —
    /// `rope_scaling`, `eos_token_id`, the whole generation config.
    let metadata: ModelMetadata

    /// - Throws: ``EngineError/unreadableFile(path:errno:)`` when `config.json`
    ///   is absent, or ``EngineError/malformedField(_:)`` when it does not
    ///   decode. Neither falls back to a default: a model whose head count was
    ///   guessed produces attention that is confidently wrong, and nothing
    ///   downstream would notice.
    init(directory: URL) throws(EngineError) {
        let url = directory.appendingPathComponent("config.json")
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw EngineError.unreadableFile(path: url.path, errno: Int32((error as NSError).code))
        }
        do {
            payload = try JSONDecoder().decode(Payload.self, from: data)
        } catch let error as DecodingError {
            throw EngineError.malformedField("config.json: \(error)")
        } catch {
            throw EngineError.malformedField("config.json: \(error)")
        }
        var flattened = MLXConfiguration.flatten(data)
        MLXConfiguration.publish(payload.rope_scaling, into: &flattened)
        metadata = flattened
    }

    /// Re-states the `rope_scaling` object as flat, named metadata keys.
    ///
    /// ``flatten(_:)`` is deliberately lossy about nested objects — the metadata
    /// vocabulary is flat — and for every other key that is fine, because
    /// anything the runtime needs is either a scalar at the top level or is on
    /// ``ArchitectureMetadata``. `rope_scaling` is the exception: the runtime has
    /// to read four of its fields to reproduce a frequency series, they are not
    /// distinguishable by type, and a wrong reading is invisible. So this one
    /// object is written back out under `rope_scaling.<field>` names that survive.
    ///
    /// - Complexity: O(1).
    private static func publish(_ scaling: Payload.RopeScaling?, into metadata: inout ModelMetadata) {
        guard let scaling else { return }
        if let kind = scaling.rope_type ?? scaling.type {
            metadata["rope_scaling.rope_type"] = .string(kind)
        }
        if let factor = scaling.factor { metadata["rope_scaling.factor"] = .float(factor) }
        if let low = scaling.low_freq_factor {
            metadata["rope_scaling.low_freq_factor"] = .float(low)
        }
        if let high = scaling.high_freq_factor {
            metadata["rope_scaling.high_freq_factor"] = .float(high)
        }
        if let trained = scaling.original_max_position_embeddings {
            metadata["rope_scaling.original_max_position_embeddings"] = .integer(Int64(trained))
        }
    }

    /// The affine quantisation this checkpoint uses, or `nil` if unquantised.
    ///
    /// MLX 4-bit at `group_size` 64 is exactly 4.5 bits per weight: four bits
    /// of weight plus one fp16 scale and one fp16 bias per 64 weights. That is
    /// the same true rate as GGUF's `Q4_0`, which matters because decode sits
    /// on the memory roof and bits per weight is very nearly the token rate.
    var quantisation: QuantisationScheme? {
        guard let quantisation = payload.quantization else { return nil }
        return .mlxAffine(bits: quantisation.bits, groupSize: quantisation.group_size)
    }

    /// The model's shape, in the engine's vocabulary.
    ///
    /// - Complexity: O(1).
    func architecture() throws(EngineError) -> ArchitectureMetadata {
        let heads = payload.num_attention_heads
        guard heads > 0, payload.hidden_size > 0, payload.num_hidden_layers > 0 else {
            throw EngineError.malformedField(
                "config.json states \(payload.num_hidden_layers) layers, "
                    + "\(payload.hidden_size) hidden, \(heads) heads")
        }
        return ArchitectureMetadata(
            architecture: payload.model_type,
            layerCount: payload.num_hidden_layers,
            embeddingDimension: payload.hidden_size,
            feedForwardDimension: payload.intermediate_size ?? 4 * payload.hidden_size,
            headCount: heads,
            keyValueHeadCount: payload.num_key_value_heads ?? heads,
            headDimension: payload.head_dim ?? payload.hidden_size / heads,
            vocabularySize: payload.vocab_size ?? 0,
            contextLength: payload.max_position_embeddings ?? 4096,
            normEpsilon: Float(payload.rms_norm_eps ?? 1e-5),
            ropeTheta: Float(payload.rope_theta ?? 10000),
            // Hugging Face rotates `(i, i + headDim/2)`, and MLX follows it.
            // GGUF's converter writes the interleaved layout instead. The
            // difference is invisible in the shapes and audible in the output,
            // which is why it is carried rather than inferred.
            ropePairing: .halved,
            activation: Self.activation(payload.hidden_act),
            tiesWordEmbeddings: payload.tie_word_embeddings ?? false,
            sparsity: sparsity())
    }

    /// Whatever the config says about how much of the model runs per token.
    ///
    /// MLX's config expresses mixture-of-experts routing, inherited from
    /// Hugging Face's `num_local_experts` and `num_experts_per_tok`. It has
    /// **no** vocabulary for nested or per-layer-embedding models — the Gemma
    /// "E4B" shape, where a 12B checkpoint reads roughly 4B per token by
    /// slicing each tensor rather than selecting whole experts. That returns
    /// `nil`, which records that the file did not say rather than asserting
    /// the model is dense.
    private func sparsity() -> SparseActivation? {
        guard payload.num_local_experts != nil || payload.num_experts_per_tok != nil else {
            return nil
        }
        return SparseActivation(
            expertCount: payload.num_local_experts,
            activeExpertCount: payload.num_experts_per_tok,
            expertFeedForwardDimension: payload.moe_intermediate_size)
    }

    private static func activation(_ name: String?) -> ActivationFunction {
        switch name {
        case "gelu": .gelu
        case "gelu_pytorch_tanh", "gelu_new": .geluTanh
        default: .silu
        }
    }

    /// The whole config as ``MetadataValue``s, so keys the engine does not
    /// model survive for whatever does model them.
    ///
    /// - Complexity: O(*n*) in JSON nodes.
    private static func flatten(_ data: Data) -> ModelMetadata {
        guard let root = try? JSONDecoder().decode(JSONValue.self, from: data),
            case .object(let fields) = root
        else { return ModelMetadata() }
        var metadata = ModelMetadata()
        for key in fields.keys.sorted() {
            guard let value = fields[key]?.metadataValue else { continue }
            metadata[key] = value
        }
        return metadata
    }
}
