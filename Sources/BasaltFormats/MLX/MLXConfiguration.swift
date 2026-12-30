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
        let num_experts: Int?
        let num_experts_per_tok: Int?
        let moe_intermediate_size: Int?
        let partial_rotary_factor: Double?
        let global_head_dim: Int?
        let num_global_key_value_heads: Int?
        let layer_types: [String]?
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

    private struct WrapperPayload: Decodable, Sendable {
        let text_config: Payload
        let quantization: Payload.Quantisation?
        let tie_word_embeddings: Bool?
    }

    private let payload: Payload
    private let quantizationOverride: Payload.Quantisation?
    private let tieOverride: Bool?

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
        let raw = [UInt8](data)
        if let wrapped = try? AemiJSON.JSONDecoder().decode(WrapperPayload.self, from: raw) {
            payload = wrapped.text_config
            quantizationOverride = wrapped.quantization
            tieOverride = wrapped.tie_word_embeddings
        } else {
            do {
                payload = try AemiJSON.JSONDecoder().decode(Payload.self, from: raw)
            } catch let error as DecodingError {
                throw EngineError.malformedField("config.json: \(error)")
            } catch {
                throw EngineError.malformedField("config.json: \(error)")
            }
            quantizationOverride = nil
            tieOverride = nil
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
        guard let quantisation = quantizationOverride ?? payload.quantization else { return nil }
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
        let rotaryDim: Int
        if let frac = payload.partial_rotary_factor, frac.isFinite, frac > 0, frac < 1 {
            let scaled = (Double(headDimension) * frac).rounded()
            rotaryDim = scaled.isFinite ? Int(Swift.max(0.0, Swift.min(Double(headDimension), scaled))) : headDimension
        } else {
            rotaryDim = headDimension
        }
        let layerAtt = try buildLayerAttention(
            layers: layers, heads: heads, localKV: keyValueHeads,
            localDim: headDimension, localRotary: rotaryDim)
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
            tiesWordEmbeddings: payload.tie_word_embeddings ?? tieOverride ?? false,
            sparsity: sparsity(),
            ropeDimension: rotaryDim,
            layerAttention: layerAtt)
    }

    private func buildLayerAttention(
        layers: Int, heads: Int, localKV: Int, localDim: Int, localRotary: Int
    ) throws(EngineError) -> [AttentionLayerGeometry]? {
        guard let types = payload.layer_types,
            payload.global_head_dim != nil || payload.num_global_key_value_heads != nil
        else { return nil }
        guard types.count == layers else {
            throw EngineError.shapeMismatch(expected: [layers], actual: [types.count])
        }
        let globalDim = payload.global_head_dim ?? localDim
        let globalKV = payload.num_global_key_value_heads ?? localKV
        let globalRot: Int
        if let frac = payload.partial_rotary_factor, frac.isFinite, frac > 0, frac < 1 {
            let scaled = (Double(globalDim) * frac).rounded()
            globalRot = scaled.isFinite ? Int(Swift.max(0.0, Swift.min(Double(globalDim), scaled))) : globalDim
        } else {
            globalRot = globalDim
        }
        var out: [AttentionLayerGeometry] = []
        out.reserveCapacity(layers)
        for kind in types {
            let isLocal = kind.lowercased().contains("sliding")
            out.append(
                try AttentionLayerGeometry(
                    headCount: heads,
                    keyValueHeadCount: isLocal ? localKV : globalKV,
                    keyDimension: isLocal ? localDim : globalDim,
                    valueDimension: isLocal ? localDim : globalDim,
                    ropeDimension: isLocal ? localRotary : globalRot))
        }
        return out
    }

    private func sparsity() -> SparseActivation? {
        let total = payload.num_local_experts ?? payload.num_experts
        guard total != nil || payload.num_experts_per_tok != nil else {
            return nil
        }
        return SparseActivation(
            expertCount: total,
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
        guard let root = try? JSONValue(AemiJSON.parse([UInt8](data)).root),
            case .object(let fields) = root
        else { return ModelMetadata() }
        var metadata = ModelMetadata()
        let sourceFields =
            if fields["hidden_size"] == nil, case .object(let inner)? = fields["text_config"] {
                inner
            } else {
                fields
            }
        for key in sourceFields.keys.sorted() {
            guard let value = sourceFields[key]?.metadataValue else { continue }
            metadata[key] = value
        }
        return metadata
    }
}
