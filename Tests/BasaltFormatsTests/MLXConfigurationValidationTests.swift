import BasaltCore
import Foundation
import Testing

@testable import BasaltFormats

@Suite("MLX configuration validation")
struct MLXConfigurationValidationTests {
    private func configuration(
        _ overrides: [String: String] = [:], omitting: Set<String> = []
    ) throws -> MLXConfiguration {
        var fields = [
            "model_type": "\"llama\"", "hidden_size": "16", "num_hidden_layers": "2",
            "num_attention_heads": "2", "num_key_value_heads": "1", "intermediate_size": "32",
            "vocab_size": "32"
        ]
        fields.merge(overrides) { _, new in new }
        for key in omitting { fields.removeValue(forKey: key) }
        let json = "{" + fields.keys.sorted().map { "\"\($0)\":\(fields[$0] ?? "null")" }.joined(separator: ",") + "}"
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("mlx-config-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(json.utf8).write(to: directory.appendingPathComponent("config.json"))
        return try MLXConfiguration(directory: directory)
    }

    private func malformed(_ fields: [String: String], naming key: String) {
        do {
            _ = try configuration(fields).architecture()
            Issue.record("invalid configuration accepted: \(fields)")
        } catch {
            guard case EngineError.malformedField(let detail) = error else {
                Issue.record("unexpected error: \(error)")
                return
            }
            #expect(detail.contains(key))
        }
    }

    @Test func `an absent feed forward width uses checked multiplication`() throws {
        let config = try configuration(
            ["hidden_size": String(Int.max), "num_attention_heads": "1", "head_dim": "8"],
            omitting: ["intermediate_size"])
        #expect(throws: EngineError.self) { try config.architecture() }
    }

    @Test func `an explicit small feed forward width never evaluates the unused huge default`() throws {
        let architecture = try configuration([
            "hidden_size": String(Int.max), "num_attention_heads": "1", "head_dim": "8"
        ])
        .architecture()
        #expect(architecture.embeddingDimension == Int.max)
        #expect(architecture.feedForwardDimension == 32)
        #expect(architecture.headDimension == 8)
    }

    @Test(arguments: [
        ("hidden_size", "0"), ("hidden_size", "-1"),
        ("num_hidden_layers", "0"), ("num_hidden_layers", "-1"),
        ("num_attention_heads", "0"), ("num_attention_heads", "-1"),
        ("num_key_value_heads", "0"), ("num_key_value_heads", "-1"),
        ("head_dim", "0"), ("head_dim", "-1"),
        ("intermediate_size", "0"), ("intermediate_size", "-1"),
        ("vocab_size", "0"), ("vocab_size", "-1"),
        ("max_position_embeddings", "0"), ("max_position_embeddings", "-1")
    ])
    func `declared nonpositive dimensions are refused naming their field`(field: String, value: String) {
        malformed([field: value], naming: field)
    }

    @Test(arguments: [(2, 3), (6, 4)])
    func `GQA counts must divide query heads rather than silently floor`(heads: Int, keyValueHeads: Int) {
        malformed(
            [
                "num_attention_heads": String(heads), "num_key_value_heads": String(keyValueHeads), "head_dim": "8"
            ], naming: "num_key_value_heads")
    }

    @Test func `an omitted head dimension cannot truncate a remainder`() {
        malformed(["hidden_size": "17"], naming: "head_dim")
    }

    @Test func `an explicit head dimension may differ from embedding divided by heads`() throws {
        let architecture = try configuration(["hidden_size": "17", "head_dim": "8"]).architecture()
        #expect(architecture.embeddingDimension == 17)
        #expect(architecture.headDimension == 8)
    }

    @Test func `query projection width is checked without allocating its declared tensor`() {
        malformed(["head_dim": String(Int.max)], naming: "head_dim")
    }

    @Test(arguments: ["rms_norm_eps", "rope_theta"], ["0", "-1", "1e300", "1e-300"])
    func `real scalars must remain positive and finite in execution precision`(field: String, value: String) {
        malformed([field: value], naming: field)
    }

    @Test func `the local Qwen MLX export retains declared geometry and packed placement`() throws {
        let directory = try ModelFixtures.require(
            URL(fileURLWithPath: "/tmp/basalt-models/mlx-qwen"), "existing Qwen2.5 MLX fixture")
        let weights = try MLXFormat.load(at: directory)
        let architecture = weights.architecture
        #expect(architecture.architecture == "qwen2")
        let dimensions: [Int] = [
            architecture.layerCount, architecture.embeddingDimension, architecture.feedForwardDimension,
            architecture.headCount, architecture.keyValueHeadCount, architecture.headDimension,
            architecture.vocabularySize, architecture.contextLength
        ]
        #expect(dimensions == [24, 896, 4864, 14, 2, 64, 151936, 32768])
        #expect(architecture.normEpsilon == 1e-6)
        #expect(architecture.ropeTheta == 1e6)
        #expect(architecture.activation == .silu)
        // Raw header: 218 weights (nine per block plus embedding/final norm), 72 Q/K/V biases.
        #expect(weights.tensorCount == 290)
        #expect(weights.tensorNames.filter { $0.hasSuffix(".weight") }.count == 218)
        #expect(weights.tensorNames.filter { $0.hasSuffix(".bias") }.count == 72)
        let query = try weights.view(of: "model.layers.0.self_attn.q_proj.weight")
        #expect(query.shape.dimensions == [896, 896])
        #expect(query.quantisation == .mlxAffine(bits: 4, groupSize: 64))
        #expect(query.scales?.count == 25088)
        #expect(query.biases?.count == 25088)
    }

    @Test func `the full loader cannot convert an unknown activation into a supported model`() throws {
        var fixture = MLXPackedFixture()
        fixture.quantisationConfiguration = nil
        fixture.shards = [[MLXPackedFixture.Tensor(name: "plain", dtype: "F32", shape: [1], data: Data(count: 4))]]
        let directory = try fixture.write()
        defer { try? FileManager.default.removeItem(at: directory) }
        let json =
            #"{"model_type":"llama","hidden_size":16,"num_hidden_layers":2,"num_attention_heads":2,"hidden_act":"relu"}"#
        try Data(json.utf8).write(to: directory.appendingPathComponent("config.json"))
        #expect(
            throws: EngineError.unsupportedArchitecture(
                feature: "MLX activation", detail: "config.json: hidden_act relu is not implemented")
        ) {
            try MLXFormat.load(at: directory)
        }
    }

    @Test func `an unknown declared activation is a named refusal not silu`() throws {
        do {
            _ = try configuration(["hidden_act": "\"relu\""]).architecture()
            Issue.record("an unsupported activation became silu")
        } catch {
            guard case EngineError.unsupportedArchitecture(let feature, let detail) = error else {
                Issue.record("unexpected error: \(error)")
                return
            }
            #expect(feature == "MLX activation")
            #expect(detail.contains("hidden_act"))
            #expect(detail.contains("relu"))
        }
    }

    @Test(arguments: [
        ("silu", ActivationFunction.silu), ("gelu", .gelu),
        ("gelu_pytorch_tanh", .geluTanh), ("gelu_new", .geluTanh)
    ])
    func `known activation spellings keep their exact meaning`(name: String, expected: ActivationFunction) throws {
        #expect(try configuration(["hidden_act": "\"\(name)\""]).architecture().activation == expected)
    }

    @Test func `absent fields retain the legacy defaults and raw unknown metadata survives`() throws {
        let config = try configuration(
            ["unmodelled": "7"], omitting: ["intermediate_size", "num_key_value_heads", "vocab_size"])
        let architecture = try config.architecture()
        #expect(architecture.feedForwardDimension == 64)
        #expect(architecture.keyValueHeadCount == 2)
        #expect(architecture.headDimension == 8)
        #expect(architecture.vocabularySize == 0)
        #expect(architecture.contextLength == 4096)
        #expect(architecture.normEpsilon == 1e-5)
        #expect(architecture.ropeTheta == 10000)
        #expect(architecture.activation == .silu)
        #expect(architecture.ropePairing == .halved)
        #expect(config.metadata["unmodelled"] == .integer(7))
    }
}
