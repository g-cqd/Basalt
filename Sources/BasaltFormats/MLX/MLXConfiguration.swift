import AemiJSON
import BasaltCore
import Foundation

struct MLXConfiguration: Sendable {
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
        let num_local_experts: Int?
        let num_experts_per_tok: Int?
        let moe_intermediate_size: Int?
        let rope_scaling: RopeScaling?

        struct Quantisation: Decodable, Sendable {
            let bits: Int
            let group_size: Int
        }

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

    let metadata: ModelMetadata

    /// Throws rather than defaulting on a missing/malformed config: a guessed head count would produce attention that is confidently wrong and undetectable downstream.
    init(directory: URL) throws(EngineError) {
        let url = directory.appendingPathComponent("config.json")
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw EngineError.unreadableFile(path: url.path, errno: Int32((error as NSError).code))
        }
        do {
            payload = try AemiJSON.JSONDecoder().decode(Payload.self, from: [UInt8](data))
        } catch let error as DecodingError {
            throw EngineError.malformedField("config.json: \(error)")
        } catch {
            throw EngineError.malformedField("config.json: \(error)")
        }
        var flattened = MLXConfiguration.flatten(data)
        MLXConfiguration.publish(payload.rope_scaling, into: &flattened)
        metadata = flattened
    }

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

    var quantisation: QuantisationScheme? {
        guard let quantisation = payload.quantization else { return nil }
        return .mlxAffine(bits: quantisation.bits, groupSize: quantisation.group_size)
    }

    func architecture() throws(EngineError) -> ArchitectureMetadata {
        let embedding = try MLXConfigurationValidation.positive(payload.hidden_size, field: "hidden_size")
        let layers = try MLXConfigurationValidation.positive(payload.num_hidden_layers, field: "num_hidden_layers")
        let heads = try MLXConfigurationValidation.positive(payload.num_attention_heads, field: "num_attention_heads")
        let keyValueHeads = try MLXConfigurationValidation.keyValueHeads(payload.num_key_value_heads, heads: heads)
        let headDimension = try MLXConfigurationValidation.headDimension(
            payload.head_dim, embedding: embedding, heads: heads)
        _ = try MLXConfigurationValidation.product(heads, headDimension, field: "head_dim query projection")
        _ = try MLXConfigurationValidation.product(keyValueHeads, headDimension, field: "head_dim KV projection")
        return ArchitectureMetadata(
            architecture: payload.model_type,
            layerCount: layers,
            embeddingDimension: embedding,
            feedForwardDimension: try MLXConfigurationValidation.feedForward(
                payload.intermediate_size, embedding: embedding),
            headCount: heads,
            keyValueHeadCount: keyValueHeads,
            headDimension: headDimension,
            vocabularySize: try MLXConfigurationValidation.vocabulary(payload.vocab_size),
            contextLength: try MLXConfigurationValidation.positive(
                payload.max_position_embeddings ?? 4096, field: "max_position_embeddings"),
            normEpsilon: try MLXConfigurationValidation.positiveFloat(
                payload.rms_norm_eps ?? 1e-5, field: "rms_norm_eps"),
            ropeTheta: try MLXConfigurationValidation.positiveFloat(payload.rope_theta ?? 10000, field: "rope_theta"),
            // MLX follows Hugging Face's (i, i+headDim/2) rotation, not GGUF's interleaved layout — wrong here is invisible in shape, audible in output.
            ropePairing: .halved,
            activation: try Self.activation(payload.hidden_act),
            tiesWordEmbeddings: payload.tie_word_embeddings ?? false,
            sparsity: sparsity())
    }

    private func sparsity() -> SparseActivation? {
        guard payload.num_local_experts != nil || payload.num_experts_per_tok != nil else {
            return nil
        }
        return SparseActivation(
            expertCount: payload.num_local_experts,
            activeExpertCount: payload.num_experts_per_tok,
            expertFeedForwardDimension: payload.moe_intermediate_size)
    }

    private static func activation(_ name: String?) throws(EngineError) -> ActivationFunction {
        switch name {
            case nil, "silu": return .silu
            case "gelu": return .gelu
            case "gelu_pytorch_tanh", "gelu_new": return .geluTanh
            case let name?:
                throw EngineError.unsupportedArchitecture(
                    feature: "MLX activation", detail: "config.json: hidden_act \(name) is not implemented")
        }
    }

    private static func flatten(_ data: Data) -> ModelMetadata {
        guard let root = try? AemiJSON.JSONDecoder().decode(JSONValue.self, from: [UInt8](data)),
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
