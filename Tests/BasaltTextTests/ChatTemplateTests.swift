import BasaltCore
import Foundation
import Testing

@testable import BasaltText

@Suite("Chat templates")
struct ChatTemplateTests {
    // MARK: - Rendering

    #if HuggingFaceTokenizers
        @Test func `a conversation renders into the exact framing the model was trained on`() throws {
            let tokenizer = try GGUFVocabularyTests.smolLM2()
            let template = try #require(tokenizer.chatTemplate)
            let rendered = try template.render(
                [.system("Be brief."), .user("Hello")], addingGenerationPrompt: false)

            #expect(
                rendered == """
                    <|im_start|>system
                    Be brief.<|im_end|>
                    <|im_start|>user
                    Hello<|im_end|>

                    """)
        }

        @Test func `the generation prompt opens an assistant turn and nothing else`() throws {
            let tokenizer = try GGUFVocabularyTests.smolLM2()
            let template = try #require(tokenizer.chatTemplate)
            let messages: [ChatMessage] = [.system("Be brief."), .user("Hello")]
            let without = try template.render(messages, addingGenerationPrompt: false)
            let with = try template.render(messages, addingGenerationPrompt: true)

            #expect(with.hasPrefix(without))
            #expect(with.dropFirst(without.count) == "<|im_start|>assistant\n")
        }

        @Test func `a template that reads a special token by name gets its text`() throws {
            // TinyLlama's ends every turn with `{{ eos_token }}`; a context without
            // it renders nothing there and the model never sees a turn end.
            let tokenizer = try GGUFVocabularyTests.tinyLlama()
            let template = try #require(tokenizer.chatTemplate)
            let rendered = try template.render([.user("Hello")], addingGenerationPrompt: true)

            #expect(rendered.contains("</s>"))
            #expect(rendered.contains("<|user|>"))
            #expect(rendered.hasSuffix("<|assistant|>\n"))
        }

        @Test func `a missing template is an absence rather than an empty string`() throws {
            var metadata = try Self.minimalByteLevelMetadata()
            metadata[GGUFVocabulary.Key.chatTemplate] = nil
            let tokenizer = try ModelTokenizer(ggufMetadata: metadata)
            #expect(tokenizer.chatTemplate == nil)
            #expect(throws: TokenizerError.noChatTemplate) {
                try tokenizer.encode([.user("hi")])
            }
        }

    #endif

    @Test func `a template that is not valid Jinja is refused at construction`() {
        #expect(throws: TokenizerError.self) {
            try ChatTemplate(source: "{% for message in messages %}{{ message.content }}")
        }
    }

    @Test func `hostile templates with recursive macros, huge ranges, or deep nesting are refused`() throws {
        // Direct macro recursion (CWE-674)
        #expect(throws: TokenizerError.self) {
            try ChatTemplate(source: "{% macro boom() %}{{ boom() }}{% endmacro %}{{ boom() }}")
        }
        // Mutual macro recursion (CWE-674)
        #expect(throws: TokenizerError.self) {
            try ChatTemplate(
                source: "{% macro a() %}{{ b() }}{% endmacro %}{% macro b() %}{{ a() }}{% endmacro %}{{ a() }}")
        }
        // Unbounded range() allocation (CWE-770)
        #expect(throws: TokenizerError.self) {
            try ChatTemplate(source: "{% for i in range(100000000) %}{{ i }}{% endfor %}")
        }
        // Small range() still works normally
        let okRange = try ChatTemplate(source: "{% for i in range(3) %}{{ i }}{% endfor %}")
        #expect(try okRange.render([.user("hi")]) == "012")
        // Excessive nesting depth (CWE-400)
        let deep = String(repeating: "{% if true %}", count: 40) + "x" + String(repeating: "{% endif %}", count: 40)
        #expect(throws: TokenizerError.self) {
            try ChatTemplate(source: deep)
        }
    }

    @Test func `every role a conversation can hold renders`() throws {
        // A role a template does not branch on drops the message silently, so
        // this asserts each one's content reaches the output rather than that
        // it is framed a particular way.
        let template = try ChatTemplate(
            source: "{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}{% endfor %}"
                + "{% if add_generation_prompt %}[go]{% endif %}")
        let rendered = try template.render(
            ChatMessage.Role.allCases.map { ChatMessage(role: $0, content: "c-\($0.rawValue)") },
            addingGenerationPrompt: true)

        for role in ChatMessage.Role.allCases {
            #expect(rendered.contains("[\(role.rawValue)]c-\(role.rawValue)"))
        }
        #expect(rendered.hasSuffix("[go]"))
    }

    #if HuggingFaceTokenizers
        // MARK: - Rendering and encoding together

        @Test func `encoding a conversation does not double the framing`() throws {
            // The template emits its own markers; asking `encode` to add them too
            // is the classic way to make a fine-tuned model answer badly. The check
            // is that the rendered text and the encoded ids decode to each other.
            let tokenizer = try GGUFVocabularyTests.smolLM2()
            let template = try #require(tokenizer.chatTemplate)
            let messages: [ChatMessage] = [.user("Hello")]
            let rendered = try template.render(messages, addingGenerationPrompt: true)
            let identifiers = try tokenizer.encode(messages, addingGenerationPrompt: true)

            #expect(tokenizer.decode(identifiers) == rendered)
            #expect(identifiers.first == tokenizer.identifier(for: "<|im_start|>"))
        }

        @Test func `an MLX checkpoint's template comes from its tokenizer config`() throws {
            let tokenizer = try RoundTripTests.llama32()
            let template = try #require(tokenizer.chatTemplate)
            let rendered = try template.render([.user("Hello")], addingGenerationPrompt: true)

            #expect(rendered.hasPrefix("<|begin_of_text|>"))
            #expect(rendered.contains("<|start_header_id|>user<|end_header_id|>"))
            #expect(rendered.hasSuffix("<|start_header_id|>assistant<|end_header_id|>\n\n"))
        }

    #endif

    // MARK: - Helpers

    /// The smallest header that builds a tokenizer, for the tests that are
    /// about something other than a vocabulary.
    static func minimalByteLevelMetadata() throws -> ModelMetadata {
        var metadata = ModelMetadata()
        metadata[GGUFVocabulary.Key.model] = .string("gpt2")
        metadata[GGUFVocabulary.Key.pre] = .string("gpt-2")
        metadata[GGUFVocabulary.Key.tokens] = .array(
            (0 ..< 128).map { .string(String(PieceEncoding.byteLevelAlphabet.scalars[$0])) })
        metadata[GGUFVocabulary.Key.merges] = .array([.string("a b")])
        metadata[GGUFVocabulary.Key.chatTemplate] = .string("{{ 'x' }}")
        return metadata
    }
}
