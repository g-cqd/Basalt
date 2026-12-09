import BasaltEngine

/// What a request asks of generation besides its prompt, whatever protocol spells it. Every endpoint decodes its own
/// field names into this and builds its engine request with `BasaltHTTPRouter.makeGenerationRequest`, so a control
/// reaches the engine the same way from OpenAI, Anthropic, Ollama and MCP, and every default is chosen in one place.
/// `nil` is "not set": the default applies.
struct GenerationControls: Sendable, Equatable {
    var maxTokens: Int?
    var temperature: Float?
    var topP: Float?
    var topK: Int?
    var minP: Float?
    var typicalP: Float?
    var topNSigma: Float?
    var presencePenalty: Float?
    var frequencyPenalty: Float?
    var repetitionPenalty: Float?
    var dryMultiplier: Float?
    var dryBase: Float?
    var dryAllowedLength: Int?
    var seed: UInt64?
    var stop: [String] = []
    /// Token ID (as a string, as JSON object keys are) to bias.
    var logitBias: [String: Float]?
    /// The JSON Schema the answer must match, as JSON text.
    var jsonSchema: String?
    /// Optional regex pattern enforced byte-for-byte via `RegexGrammar`.
    var regexPattern: String?
    /// Optional llama.cpp GBNF recursive grammar (`root ::= ...`).
    var gbnfGrammar: String?
    var tools: [ToolDefinitionWire] = []
    var toolChoice: BasaltEngineSession.ToolChoice = .auto
    /// `nil`: none. Otherwise each token's log-probability with this many likeliest alternatives.
    var logprobs: Int?

    /// Returns a client-facing error detail if `toolChoice` conflicts with `tools`, else `nil`.
    func validateToolChoice() -> String? {
        switch toolChoice {
            case .auto, .none: return nil
            case .required:
                return tools.isEmpty ? "tool_choice requires at least one tool." : nil
            case .function(let name):
                return tools.contains(where: { $0.function.name == name })
                    ? nil : "tool_choice names unknown tool '\(name)'."
        }
    }
}

/// A request's prompt: turns the model's template renders, or raw text it receives as written.
enum PromptInput: Sendable {
    case turns([BasaltEngineSession.Turn])
    case raw(String)
}

extension BasaltHTTPRouter {
    /// Completion tokens when neither the request nor the profile says, before a thinking model's larger default.
    static let fallbackMaxTokens = 256

    /// The engine request for `input` and `controls`, with every default resolved the same way for every protocol:
    /// the request's value, else the profile's, else the session's (which a thinking model raises), else the fallback.
    /// A templated prompt gets the profile's system prefix and thinking mode; a raw prompt is left as written, and
    /// takes thinking defaults only when the request sets thinking itself.
    static func makeGenerationRequest(
        _ input: PromptInput,
        suffix: String? = nil,
        spmInfill: Bool = false,
        images: [String] = [],
        controls: GenerationControls,
        thinking requested: Thinking,
        continueFinalMessage: Bool = false,
        session: BasaltEngineSession,
        profile: BasaltModelRegistry.Profile?
    ) -> BasaltEngineSession.GenerationRequest {
        var turns: [BasaltEngineSession.Turn] = []
        var rawPrompt: String?
        let thinking: Thinking
        let thinkingDefaults: Bool
        switch input {
            case .turns(let given):
                turns = given
                if let prefix = profile?.systemPrefix {
                    turns.insert(BasaltEngineSession.Turn(role: "system", content: prefix), at: 0)
                }
                thinking = resolve(requested, profile: profile)
                thinkingDefaults = true
            case .raw(let text):
                rawPrompt = text
                thinking = requested
                thinkingDefaults = requested.mode != .automatic || requested.budget != nil
        }
        let mode: BasaltEngineSession.ThinkingMode = thinkingDefaults ? thinking.mode : .disabled
        return BasaltEngineSession.GenerationRequest(
            turns: turns,
            rawPrompt: rawPrompt,
            suffix: suffix,
            spmInfill: spmInfill,
            maxTokens: controls.maxTokens ?? profile?.defaultMaxTokens
                ?? session.defaultMaxTokens(thinking: mode, fallback: fallbackMaxTokens),
            temperature: controls.temperature ?? profile?.defaultTemperature
                ?? session.defaultTemperature(thinking: mode, fallback: 0.0),
            topP: controls.topP,
            topK: controls.topK,
            minP: controls.minP,
            typicalP: controls.typicalP,
            topNSigma: controls.topNSigma,
            presencePenalty: controls.presencePenalty ?? 0,
            frequencyPenalty: controls.frequencyPenalty ?? 0,
            repetitionPenalty: controls.repetitionPenalty ?? 1,
            dryMultiplier: controls.dryMultiplier ?? 0,
            dryBase: controls.dryBase ?? 1.75,
            dryAllowedLength: controls.dryAllowedLength ?? 2,
            seed: resolveRequestSeed(controls.seed),
            stopStrings: controls.stop,
            logitBias: parseLogitBias(controls.logitBias),
            jsonSchema: controls.jsonSchema,
            regexPattern: controls.regexPattern,
            gbnfGrammar: controls.gbnfGrammar,
            tools: controls.tools,
            toolChoice: controls.toolChoice,
            imageSources: images,
            continueFinalMessage: continueFinalMessage,
            thinking: thinking.mode,
            thinkingBudget: thinking.budget,
            logprobs: controls.logprobs)
    }
}
