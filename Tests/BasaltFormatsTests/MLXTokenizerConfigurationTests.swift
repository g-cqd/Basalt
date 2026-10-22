import BasaltCore
import Foundation
import Testing

@testable import BasaltFormats

@Suite("MLX tokenizer settings")
struct MLXTokenizerConfigurationTests {
    @Test func `a loaded MLX model states its chat template under GGUF's own key`() throws {
        let directory = try #require(
            ModelFixtures.mlxDirectory, "fixture missing: MLX Llama 3.2")
        let weights = try MLXFormat.load(at: directory)
        let template = try #require(
            weights.metadata[MLXTokenizerConfiguration.Key.chatTemplate]?.stringValue)

        // The same key a GGUF file writes, so a caller need not know which
        // format the model arrived in to find out how to frame a turn.
        #expect(template.contains("<|start_header_id|>"))
        #expect(weights.metadata["tokenizer.chat_template"]?.stringValue == template)
    }

    @Test func `the special tokens are lifted as the text they are, not as ids`() throws {
        let directory = try #require(
            ModelFixtures.mlxDirectory, "fixture missing: MLX Llama 3.2")
        let metadata = try MLXFormat.load(at: directory).metadata

        #expect(
            metadata[MLXTokenizerConfiguration.Key.beginOfSequence]?.stringValue
                == "<|begin_of_text|>")
        #expect(metadata[MLXTokenizerConfiguration.Key.endOfSequence]?.stringValue == "<|eot_id|>")
        #expect(
            metadata[MLXTokenizerConfiguration.Key.tokenizerClass]?.stringValue
                == "PreTrainedTokenizerFast")
        // The end-of-sequence *set* is in `config.json` and survives untouched,
        // which is where the several ids a Llama 3 turn can end on live.
        #expect(metadata["eos_token_id"]?.intArrayValue == [128_001, 128_008, 128_009])
    }

    @Test func `a special token written as an object is read as its content`() throws {
        let directory = try Self.directory(
            tokenizerConfig: """
                {"bos_token": {"content": "<s>", "lstrip": false}, "eos_token": "</s>"}
                """)
        defer { try? FileManager.default.removeItem(at: directory) }
        var metadata = ModelMetadata()
        try #require(MLXTokenizerConfiguration(directory: directory)).contribute(to: &metadata)

        #expect(metadata[MLXTokenizerConfiguration.Key.beginOfSequence]?.stringValue == "<s>")
        #expect(metadata[MLXTokenizerConfiguration.Key.endOfSequence]?.stringValue == "</s>")
    }

    @Test func `a named list of templates contributes the default one`() throws {
        let directory = try Self.directory(
            tokenizerConfig: """
                {"chat_template": [{"name": "tool_use", "template": "T"},
                                   {"name": "default", "template": "D"}]}
                """)
        defer { try? FileManager.default.removeItem(at: directory) }
        var metadata = ModelMetadata()
        try #require(MLXTokenizerConfiguration(directory: directory)).contribute(to: &metadata)

        #expect(metadata[MLXTokenizerConfiguration.Key.chatTemplate]?.stringValue == "D")
    }

    @Test func `a sidecar jinja file wins over the one embedded in JSON`() throws {
        // `transformers` now writes templates to `chat_template.jinja`, and a
        // checkpoint mid-migration has both. The file is the newer of the two.
        let directory = try Self.directory(
            tokenizerConfig: #"{"chat_template": "old"}"#, chatTemplate: "new")
        defer { try? FileManager.default.removeItem(at: directory) }
        var metadata = ModelMetadata()
        try #require(MLXTokenizerConfiguration(directory: directory)).contribute(to: &metadata)

        #expect(metadata[MLXTokenizerConfiguration.Key.chatTemplate]?.stringValue == "new")
    }

    @Test func `a directory with no tokenizer settings contributes nothing`() throws {
        let directory = try Self.directory(tokenizerConfig: nil)
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(MLXTokenizerConfiguration(directory: directory) == nil)
    }

    @Test func `settings that do not parse are an absence, not a failed load`() throws {
        // A malformed sidecar must not stop the weights loading: the model is
        // still runnable, it just cannot frame a conversation.
        let directory = try Self.directory(tokenizerConfig: "{not json")
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(MLXTokenizerConfiguration(directory: directory) == nil)
    }

    static func directory(tokenizerConfig: String?, chatTemplate: String? = nil) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("mlx-settings-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        if let tokenizerConfig {
            try Data(tokenizerConfig.utf8)
                .write(to: directory.appendingPathComponent("tokenizer_config.json"))
        }
        if let chatTemplate {
            try Data(chatTemplate.utf8)
                .write(to: directory.appendingPathComponent("chat_template.jinja"))
        }
        return directory
    }
}
