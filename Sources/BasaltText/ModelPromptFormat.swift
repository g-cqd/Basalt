public import BasaltCore
import Foundation

/// How a model's prompts are built: its own chat template, rendered as `transformers`' `apply_chat_template`
/// renders it, wherever the template runs.
///
/// The engine's hand-written framings (`GGUFTokenizer.formatChat`) know five families' turn markers and nothing
/// else: not a template's tool section, nor its tool-call syntax, nor how it renders past reasoning, nor a
/// generation prompt it computes. The template knows all of it, so it is the prompt whenever it can be run, and
/// the framings remain for checkpoints with no template or one the Jinja engine refuses.
///
/// Rendered text is encoded with every added token mapped whole — what `tokenizers` does with
/// `add_special_tokens=False` — and the BOS token prepended only where the tokenizer adds one and the template did
/// not write it.
public struct ModelPromptFormat: Sendable {
    /// The template, when it renders a probe conversation; `nil` sends every prompt to the framings.
    public let template: ChatTemplate?
    public let reasoning: ReasoningFormat?
    /// Fill-in-the-middle tokens when the model supports code infill; `nil` otherwise.
    public let fim: FIMFormat?
    /// Control and user-defined tokens, matched whole wherever they appear in rendered text.
    public let addedTokens: [String]
    let tokenizer: GGUFTokenizer

    public init(weights: ModelWeights, tokenizer: GGUFTokenizer) {
        self.tokenizer = tokenizer
        fim = FIMFormat.detect(metadata: weights.metadata) { tokenizer.tokenID(for: $0) }
        addedTokens = Self.addedTokens(metadata: weights.metadata, tokenizer: tokenizer)
        let source = weights.metadata["tokenizer.chat_template"]?.stringValue
        let tokenStrings = Self.tokenStrings(of: tokenizer)
        if let source, let template = try? ChatTemplate(source: source, tokenStrings: tokenStrings),
            let probe = Self.probe(template)
        {
            self.template = template
            reasoning = probe
        } else {
            template = nil
            reasoning = ReasoningFormat.detect(chatTemplate: source) { tokenizer.tokenID(for: $0) != nil }
        }
    }

    /// The reasoning format a template shows when rendered, or what its text says when it cannot be: for readers
    /// that load no tokenizer, like `ModelInfo`.
    public static func reasoningFormat(
        chatTemplate source: String?, hasToken: (String) -> Bool
    ) -> ReasoningFormat? {
        if let source, let template = try? ChatTemplate(source: source), let probe = probe(template) {
            return probe
        }
        return ReasoningFormat.detect(chatTemplate: source, hasToken: hasToken)
    }

    /// The prompt for `turns` through the model's own template.
    ///
    /// - Parameters:
    ///   - turns: The conversation, as `messages`.
    ///   - tools: Tool definitions in the OpenAI shape; pass them only when ``ChatTemplate/readsTools``.
    ///   - thinking: `enable_thinking`; `nil` leaves the template's default. A template that does not read it
    ///     gets the empty block appended where thinking is switched off.
    ///   - continueFinalMessage: Leave the last turn open, cut after its content as `transformers` cuts it.
    /// - Returns: The prompt's token ids, or `nil` when the template is absent or refuses `turns` (several refuse
    ///   a system message, or two user turns in a row), for the caller to frame by hand.
    public func promptTokens(
        turns: [ChatTurn], tools: [TemplateValue] = [], thinking: Bool?, continueFinalMessage: Bool = false
    ) -> [Int]? {
        guard let template else { return nil }
        var variables: [String: TemplateValue] = [:]
        if reasoning != nil, let thinking { variables["enable_thinking"] = .boolean(thinking) }
        let continued = continueFinalMessage && !turns.isEmpty
        guard
            var text = try? template.render(
                messages: turns, tools: tools, variables: variables, addingGenerationPrompt: !continued)
        else { return nil }
        if continued {
            let final = (turns.last?.content ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            guard !final.isEmpty, let end = text.range(of: final, options: .backwards) else { return nil }
            text = String(text[..<end.upperBound])
        } else if thinking == false, let reasoning, !reasoning.honoursDisabling {
            if text.hasSuffix(reasoning.enabledPrompt) { text.removeLast(reasoning.enabledPrompt.count) }
            text += reasoning.disabledPrompt
        }
        return encode(text)
    }

    /// `text` with the added tokens mapped, and the BOS token where the tokenizer wants one and `text` has none.
    public func encode(_ text: String) -> [Int] {
        var ids = tokenizer.encode(text, mappingAddedTokens: addedTokens)
        if tokenizer.addsBOSToken, let bos = tokenizer.bosToken, ids.first != bos { ids.insert(bos, at: 0) }
        return ids
    }

    // MARK: - Probing

    /// What the template appends after a user turn with thinking on and off, read as a ``ReasoningFormat``;
    /// `nil` (the double optional's inner one) for a template with no reasoning, outer `nil` when it does not render.
    static func probe(_ template: ChatTemplate) -> ReasoningFormat?? {
        let turns = [ChatTurn(role: "user", content: "Hello.")]
        func render(_ thinking: Bool?, prompt: Bool) -> String? {
            let variables: [String: TemplateValue] = thinking.map { ["enable_thinking": .boolean($0)] } ?? [:]
            return try? template.render(messages: turns, variables: variables, addingGenerationPrompt: prompt)
        }
        guard let base = render(nil, prompt: false), let enabled = render(true, prompt: true),
            let disabled = render(false, prompt: true), enabled.hasPrefix(base), disabled.hasPrefix(base)
        else { return nil }
        let open = "<think>"
        let close = "</think>"
        let on = String(enabled.dropFirst(base.count))
        let off = String(disabled.dropFirst(base.count))
        guard on.contains(open) || off.contains(open) || template.source.contains(open) else { return .some(nil) }
        let honours = on != off
        // The assistant header: what precedes the block in the switched-off prompt, else in the switched-on one.
        let header: Substring =
            if honours, let block = off.range(of: open) {
                off[..<block.lowerBound]
            } else if let block = on.range(of: open, options: .backwards) {
                on[..<block.lowerBound]
            } else {
                on[...]
            }
        let empty = open + "\n\n" + close + "\n\n"
        return ReasoningFormat(
            enabledPrompt: String(on.dropFirst(header.count)),
            disabledPrompt: honours && off.hasPrefix(header) ? String(off.dropFirst(header.count)) : empty,
            honoursDisabling: honours)
    }

    // MARK: - Vocabulary

    /// GGUF token types 3 (control) and 4 (user-defined): what `tokenizers` matches whole as added tokens.
    static func addedTokens(metadata: ModelMetadata, tokenizer: GGUFTokenizer) -> [String] {
        guard let types = metadata["tokenizer.ggml.token_type"]?.intArrayValue,
            let tokens = metadata["tokenizer.ggml.tokens"]?.arrayValue, tokens.count == types.count
        else {
            let tags = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]
            return tokenizer.controlLikeTokens + tags.filter { tokenizer.tokenID(for: $0) != nil }
        }
        return types.indices.compactMap { index in
            types[index] == 3 || types[index] == 4 ? tokens[index].stringValue : nil
        }
    }

    /// `bos_token` and `eos_token`, which templates print by name.
    static func tokenStrings(of tokenizer: GGUFTokenizer) -> [String: String] {
        var strings: [String: String] = [:]
        if let bos = tokenizer.bosToken.flatMap(tokenizer.tokenString(of:)) { strings["bos_token"] = bos }
        if let eos = tokenizer.eosToken.flatMap(tokenizer.tokenString(of:)) { strings["eos_token"] = eos }
        return strings
    }
}
