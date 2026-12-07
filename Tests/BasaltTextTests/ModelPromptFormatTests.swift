import BasaltCore
import Testing

@testable import BasaltText

/// The model's own template as the prompt: rendered with tools, tool calls and past reasoning, and probed for its
/// thinking convention instead of read for literals.
@Suite("Model prompt format")
struct ModelPromptFormatTests {
    /// Qwen3: the model opens the block itself; `enable_thinking=false` prefills the empty one.
    static let qwen3 = #"""
        {%- for message in messages %}{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}{%- endfor %}
        {%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- endif %}{%- endif %}
        """#

    /// DeepSeek-R1 distills: the prompt opens the block, and nothing switches it off.
    static let r1 = #"""
        {%- for message in messages %}{%- if message.role == 'user' %}{{ '<｜User｜>' + message.content }}{%- endif %}{%- endfor %}
        {%- if add_generation_prompt %}{{ '<｜Assistant｜><think>\n' }}{%- endif %}
        """#

    /// A template whose generation prompt is computed: no literal says `<think>\n`, so only rendering finds it.
    static let computed = #"""
        {%- set tag = 'think' %}
        {%- for message in messages %}{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}{%- endfor %}
        {%- if add_generation_prompt %}{{- '<|im_start|>assistant\n<' ~ tag ~ '>\n' }}{%- endif %}
        """#

    private static func format(_ source: String) throws -> ReasoningFormat? {
        let template = try ChatTemplate(source: source)
        return try #require(ModelPromptFormat.probe(template))
    }

    @Test func `each convention is found by rendering`() throws {
        let ornith = try #require(try Self.format(OrnithTemplate.source))
        #expect(ornith.enabledPrompt == "<think>\n")
        #expect(ornith.disabledPrompt == "<think>\n\n</think>\n\n")
        #expect(ornith.opensInPrompt && ornith.honoursDisabling)

        let qwen3 = try #require(try Self.format(Self.qwen3))
        #expect(qwen3.enabledPrompt.isEmpty && !qwen3.opensInPrompt && qwen3.honoursDisabling)

        let r1 = try #require(try Self.format(Self.r1))
        #expect(r1.enabledPrompt == "<think>\n" && r1.opensInPrompt && !r1.honoursDisabling)
        #expect(r1.disabledPrompt == "<think>\n\n</think>\n\n")

        // What reading literals missed: the opening tag assembled from a variable.
        let computed = try #require(try Self.format(Self.computed))
        #expect(computed.opensInPrompt)
        #expect(ReasoningFormat.detect(chatTemplate: Self.computed, hasToken: { _ in true }) == nil)
    }

    @Test func `a template with no reasoning probes to none`() throws {
        let plain = #"""
            {%- for message in messages %}{{ message.content }}{%- endfor %}{%- if add_generation_prompt %}A:{%- endif %}
            """#
        #expect(try Self.format(plain) == nil)
    }

    /// Tools, a tool call in history, its response, and past reasoning, each where Ornith's template puts them.
    @Test func `Ornith's template renders tools, calls, responses and reasoning in its own syntax`() throws {
        let template = try ChatTemplate(source: OrnithTemplate.source)
        #expect(template.readsTools)
        let tool: TemplateValue = .object([
            ("type", .string("function")),
            (
                "function",
                .object([
                    ("name", .string("get_weather")), ("description", .string("Current weather.")),
                    (
                        "parameters",
                        .object([
                            ("type", .string("object")),
                            ("properties", .object([("city", .object([("type", .string("string"))]))])),
                            ("required", .array([.string("city")]))
                        ])
                    )
                ])
            )
        ])
        let turns = [
            ChatTurn(role: "system", content: "Be brief."),
            ChatTurn(role: "user", content: "Weather in Paris?"),
            ChatTurn(
                role: "assistant", content: "", reasoning: "I should look it up.",
                toolCalls: [
                    ChatToolCall(
                        id: "call_1", name: "get_weather",
                        arguments: .object([("city", .string("Paris")), ("days", .integer(2))]))
                ]),
            ChatTurn(role: "tool", content: "18°C, clear", toolCallID: "call_1", name: "get_weather")
        ]
        let text = try template.render(messages: turns, tools: [tool], variables: [:])
        #expect(
            text.hasPrefix("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{"))
        #expect(text.contains(#""name": "get_weather""#) || text.contains(#""name":"get_weather""#))
        #expect(text.contains("</IMPORTANT>\n\nBe brief.<|im_end|>"))
        #expect(
            text.contains(
                "<|im_start|>assistant\n<think>\nI should look it up.\n</think>\n\n<tool_call>\n<function=get_weather>\n"
                    + "<parameter=city>\nParis\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>"
                    + "<|im_end|>"))
        #expect(text.contains("<|im_start|>user\n<tool_response>\n18°C, clear\n</tool_response><|im_end|>"))
        #expect(text.hasSuffix("<|im_start|>assistant\n<think>\n"))
    }
}
