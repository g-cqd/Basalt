import Jinja

/// The model's own conversation format, compiled once.
///
/// A checkpoint's chat template is a Jinja program, and running it is not
/// optional politeness: an instruction-tuned model was trained on exactly one
/// framing of a turn, and a prompt assembled by string concatenation that gets
/// a newline or a header token wrong produces a model that answers, plausibly,
/// worse — with no error anywhere. Both formats ship the same thing under
/// different names (GGUF's `tokenizer.chat_template`, Hugging Face's
/// `chat_template` in `tokenizer_config.json`), so both arrive here.
///
/// Compiled at construction rather than per render because the templates are
/// not small — Gemma 4's is 5 KB of macros — and a generation loop that
/// re-renders on every turn would pay the parse each time.
public struct ChatTemplate: Sendable {
    private let template: Template

    /// The special-token *strings* templates reference by name.
    ///
    /// Llama 3's opens with `{{ bos_token }}` and TinyLlama's closes every turn
    /// with `{{ eos_token }}`. A template that reads a name the context does not
    /// hold renders it as nothing, which loses the BOS silently, so these are
    /// supplied rather than left undefined.
    private let tokenStrings: [String: String]

    /// - Parameters:
    ///   - source: The Jinja program the checkpoint ships.
    ///   - tokenStrings: `bos_token`, `eos_token` and friends, by the names a
    ///     template uses.
    /// - Throws: ``TokenizerError/chatTemplateFailed(reason:)`` when the source
    ///   does not parse.
    /// - Complexity: O(*n*) in the source's length.
    public init(source: String, tokenStrings: [String: String] = [:]) throws(TokenizerError) {
        do {
            // Both flags match what `transformers` renders with. Without them a
            // template's own indentation and block delimiters land in the
            // prompt, which is invisible in a diff and audible in the output.
            template = try Template(source, with: .init(lstripBlocks: true, trimBlocks: true))
        } catch {
            throw TokenizerError.chatTemplateFailed(reason: String(describing: error))
        }
        self.tokenStrings = tokenStrings
    }

    /// Renders a conversation into the exact text the model was trained on.
    ///
    /// - Parameter addingGenerationPrompt: Whether to append the opening of an
    ///   assistant turn. `true` is what makes the model reply; `false` renders
    ///   the transcript as-is, which is what scoring an existing conversation
    ///   or building a prefix cache needs.
    /// - Throws: ``TokenizerError/chatTemplateFailed(reason:)``, which includes
    ///   the templates that deliberately raise — several refuse a system
    ///   message, and several refuse two user turns in a row.
    /// - Complexity: O(*n*) in the rendered length.
    public func render(
        _ messages: [ChatMessage], addingGenerationPrompt: Bool = true
    ) throws(TokenizerError) -> String {
        var context: [String: Value] = [
            "messages": .array(
                messages.map { message in
                    .object([
                        "role": .string(message.role.rawValue),
                        "content": .string(message.content),
                    ])
                }),
            "add_generation_prompt": .boolean(addingGenerationPrompt),
        ]
        for (name, text) in tokenStrings { context[name] = .string(text) }
        do {
            return try template.render(context)
        } catch {
            throw TokenizerError.chatTemplateFailed(reason: String(describing: error))
        }
    }
}
