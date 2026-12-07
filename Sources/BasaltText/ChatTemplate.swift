import Jinja

/// A checkpoint's chat template is a Jinja program; both formats ship the same thing under different names — GGUF's `tokenizer.chat_template`, Hugging Face's `chat_template` in `tokenizer_config.json`.
public struct ChatTemplate: Sendable {
    private let template: Template
    /// Whether the template reads the `tools` variable. One that does not would drop the tools without a word, so a
    /// caller that has tools describes them some other way.
    public let readsTools: Bool
    /// The Jinja source, as the checkpoint ships it.
    public let source: String

    /// Templates reference these by name (Llama 3: `{{ bos_token }}`, TinyLlama: `{{ eos_token }}` every turn); Jinja renders an unset name as nothing, silently dropping it if not supplied here.
    private let tokenStrings: [String: String]

    public init(source: String, tokenStrings: [String: String] = [:]) throws(TokenizerError) {
        do {
            // Both flags match what `transformers` renders with — without them, the template's own indentation and block delimiters land in the prompt.
            template = try Template(source, with: .init(lstripBlocks: true, trimBlocks: true))
        } catch {
            throw TokenizerError.chatTemplateFailed(reason: String(describing: error))
        }
        self.tokenStrings = tokenStrings
        readsTools = source.contains("tools")
        self.source = source
    }

    /// Renders `messages` with `tools` and template `variables` (`enable_thinking`, …), as `transformers`'
    /// `apply_chat_template` does with keyword arguments.
    public func render(
        messages: [ChatTurn], tools: [TemplateValue] = [], variables: [String: TemplateValue] = [:],
        addingGenerationPrompt: Bool = true
    ) throws(TokenizerError) -> String {
        var context: [String: Value] = [
            "messages": .array(messages.map(\.templateValue.jinja)),
            "add_generation_prompt": .boolean(addingGenerationPrompt)
        ]
        if !tools.isEmpty { context["tools"] = .array(tools.map(\.jinja)) }
        for (name, value) in variables { context[name] = value.jinja }
        for (name, text) in tokenStrings { context[name] = .string(text) }
        do {
            return try template.render(context)
        } catch {
            throw TokenizerError.chatTemplateFailed(reason: String(describing: error))
        }
    }

    /// Throws `chatTemplateFailed` for templates that deliberately raise — several refuse a system message, and several refuse two user turns in a row.
    public func render(
        _ messages: [ChatMessage], addingGenerationPrompt: Bool = true
    ) throws(TokenizerError) -> String {
        var context: [String: Value] = [
            "messages": .array(
                messages.map { message in
                    .object([
                        "role": .string(message.role.rawValue),
                        "content": .string(message.content)
                    ])
                }),
            "add_generation_prompt": .boolean(addingGenerationPrompt)
        ]
        for (name, text) in tokenStrings { context[name] = .string(text) }
        do {
            return try template.render(context)
        } catch {
            throw TokenizerError.chatTemplateFailed(reason: String(describing: error))
        }
    }
}
