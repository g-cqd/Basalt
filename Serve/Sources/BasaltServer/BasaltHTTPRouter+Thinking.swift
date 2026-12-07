import BasaltEngine

/// What each wire protocol's thinking parameters ask of the engine.
///
/// - OpenAI chat: `reasoning_effort` (`none` off; `minimal` 256, `low` 1024 and `medium` 4096 reasoning
///   tokens; `high` unbounded), `thinking_budget`, and `enable_thinking` top-level or in
///   `chat_template_kwargs`. An explicit switch overrides the effort's; an explicit budget overrides the
///   effort's.
/// - Anthropic messages: `thinking: {type: "enabled", budget_tokens: N}` or `{type: "disabled"}`.
/// - Ollama: `think: true|false`.
///
/// A model that does not reason ignores all of them.
/// The OpenAI-style thinking fields, shared by chat and legacy completions.
protocol OpenAIThinkingParameters {
    var reasoning_effort: String? { get }
    var thinking_budget: Int? { get }
    var enable_thinking: Bool? { get }
    var chat_template_kwargs: ChatTemplateKwargsWire? { get }
}

extension ChatCompletionRequest: OpenAIThinkingParameters {}
extension TextCompletionRequest: OpenAIThinkingParameters {}

extension BasaltHTTPRouter {
    typealias Thinking = (mode: BasaltEngineSession.ThinkingMode, budget: Int?)

    static let effortBudgets: [String: Int] = ["minimal": 256, "low": 1024, "medium": 4096]

    static func thinking(of decoded: some OpenAIThinkingParameters) -> Thinking {
        var mode = BasaltEngineSession.ThinkingMode.automatic
        var budget: Int?
        if let effort = decoded.reasoning_effort?.lowercased() {
            if effort == "none" {
                mode = .disabled
            } else {
                mode = .enabled
                budget = effortBudgets[effort]
            }
        }
        if let budgetTokens = decoded.thinking_budget { budget = budgetTokens }
        if let flag = decoded.chat_template_kwargs?.enable_thinking ?? decoded.enable_thinking {
            mode = flag ? .enabled : .disabled
        }
        return (mode, budget)
    }

    static func thinking(of setting: AnthropicThinkingWire?) -> Thinking {
        switch setting?.type {
            case "enabled": (.enabled, setting?.budget_tokens)
            case "disabled": (.disabled, nil)
            default: (.automatic, nil)
        }
    }

    /// `requested`, with the profile's mode where the request left it automatic.
    static func resolve(_ requested: Thinking, profile: BasaltModelRegistry.Profile?) -> Thinking {
        guard requested.mode == .automatic, let mode = profile?.thinking else { return requested }
        return (mode, requested.budget)
    }

    static func thinking(ollama think: Bool?) -> Thinking {
        switch think {
            case true: (.enabled, nil)
            case false: (.disabled, nil)
            case nil: (.automatic, nil)
        }
    }
}
