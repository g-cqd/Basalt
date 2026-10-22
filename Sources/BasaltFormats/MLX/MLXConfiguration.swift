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
            // MLX follows Hugging Face's (i, i+headDim/2) rotation, not GGUF's interleaved layout — wrong here is invisible in shape, audible in output.
            ropePairing: .halved,
            activation: Self.activation(payload.hidden_act),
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

    private static func activation(_ name: String?) -> ActivationFunction {
        switch name {
            case "gelu": .gelu
            case "gelu_pytorch_tanh", "gelu_new": .geluTanh
            default: .silu
        }
    }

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
