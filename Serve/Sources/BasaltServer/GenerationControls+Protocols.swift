import BasaltEngine

/// Each protocol's spelling of the generation controls. A field a protocol has no name for is not set; Basalt's own
/// extensions on Anthropic and Ollama use the OpenAI chat names.
extension GenerationControls {
    static func clampedLogprobs(enabled: Bool?, top: Int?) -> Int? {
        enabled == true ? Swift.min(20, Swift.max(0, top ?? 0)) : nil
    }

    init(_ request: ChatCompletionRequest) {
        self.init(
            maxTokens: request.max_completion_tokens ?? request.max_tokens, temperature: request.temperature,
            topP: request.top_p, topK: request.top_k, minP: request.min_p, typicalP: request.typical_p,
            topNSigma: request.top_n_sigma, presencePenalty: request.presence_penalty,
            frequencyPenalty: request.frequency_penalty, repetitionPenalty: request.repetition_penalty,
            dryMultiplier: request.dry_multiplier, dryBase: request.dry_base,
            dryAllowedLength: request.dry_allowed_length, seed: request.seed, stop: request.stop?.strings ?? [],
            logitBias: request.logit_bias,
            jsonSchema: BasaltHTTPRouter.resolveJSONSchema(from: request.response_format),
            regexPattern: request.guided_regex,
            gbnfGrammar: request.grammar,
            tools: request.tools ?? [],
            toolChoice: request.tool_choice?.engineChoice ?? .auto,
            logprobs: Self.clampedLogprobs(enabled: request.logprobs, top: request.top_logprobs))
    }

    init(_ request: TextCompletionRequest) {
        self.init(
            maxTokens: request.max_tokens, temperature: request.temperature, topP: request.top_p,
            topK: request.top_k, minP: request.min_p, typicalP: request.typical_p, topNSigma: request.top_n_sigma,
            presencePenalty: request.presence_penalty, frequencyPenalty: request.frequency_penalty,
            repetitionPenalty: request.repetition_penalty, dryMultiplier: request.dry_multiplier,
            dryBase: request.dry_base, dryAllowedLength: request.dry_allowed_length, seed: request.seed,
            stop: request.stop?.strings ?? [], logitBias: request.logit_bias,
            jsonSchema: BasaltHTTPRouter.resolveJSONSchema(from: request.response_format),
            regexPattern: request.guided_regex,
            gbnfGrammar: request.grammar,
            logprobs: request.logprobs.map { Swift.min(20, Swift.max(0, $0)) })
    }

    init(_ request: AnthropicMessagesRequest) {
        let tools = (request.tools ?? [])
            .map { tool in
                ToolDefinitionWire(
                    type: "function",
                    function: ToolDefinitionWire.FunctionSpec(
                        name: tool.name, description: tool.description, parameters: tool.input_schema))
            }
        let schema = request.output_format.flatMap { $0.type == "json_schema" ? $0.schema?.jsonString() : nil }
        self.init(
            maxTokens: request.max_tokens, temperature: request.temperature, topP: request.top_p,
            topK: request.top_k, minP: request.min_p, typicalP: request.typical_p, topNSigma: request.top_n_sigma,
            presencePenalty: request.presence_penalty, frequencyPenalty: request.frequency_penalty,
            repetitionPenalty: request.repetition_penalty, dryMultiplier: request.dry_multiplier,
            dryBase: request.dry_base, dryAllowedLength: request.dry_allowed_length, seed: request.seed,
            stop: request.stop_sequences ?? [], logitBias: request.logit_bias, jsonSchema: schema,
            regexPattern: request.guided_regex, gbnfGrammar: request.grammar, tools: tools,
            toolChoice: request.tool_choice?.engineChoice ?? .auto,
            logprobs: Self.clampedLogprobs(enabled: request.logprobs, top: request.top_logprobs))
    }

    /// Ollama's `options`, its request-level `format` (`"json"` or a schema), `logprobs` and, on `/api/chat`, `tools`.
    init(
        ollama options: OllamaOptions?, format: RawJSONValue?, tools: [ToolDefinitionWire]? = nil,
        logprobs: Bool? = nil, topLogprobs: Int? = nil
    ) {
        let schema: String? =
            switch format {
                case .string("json"): #"{"type":"object","additionalProperties":true}"#
                case .object: format?.jsonString()
                default: nil
            }
        self.init(
            // Ollama's -1 (and 0) is "no limit": the default applies rather than a negative budget.
            maxTokens: options?.num_predict.flatMap { $0 > 0 ? $0 : nil }, temperature: options?.temperature,
            topP: options?.top_p,
            topK: options?.top_k, minP: options?.min_p, typicalP: options?.typical_p,
            presencePenalty: options?.presence_penalty, frequencyPenalty: options?.frequency_penalty,
            repetitionPenalty: options?.repeat_penalty, seed: options?.seed, stop: options?.stop ?? [],
            jsonSchema: schema, tools: tools ?? [],
            logprobs: Self.clampedLogprobs(enabled: logprobs, top: topLogprobs))
    }
}
