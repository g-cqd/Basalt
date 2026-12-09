import BasaltCore

extension BasaltEngineSession {
    /// Whether a reasoning model thinks before it answers. A model with no ``ReasoningFormat`` ignores it.
    public enum ThinkingMode: String, Sendable, Equatable {
        /// The template's own default: on, for every reasoning family here.
        case automatic
        case enabled
        /// The empty block the template prefills to make the model answer directly.
        case disabled
    }

    /// One conversation turn, with what a chat template renders beyond its text.
    public struct Turn: Sendable {
        public var role: String
        public var content: String
        /// The reasoning an assistant turn wrote before `content`, as a client sends it back.
        public var reasoning: String?
        /// The calls an assistant turn made.
        public var toolCalls: [ToolCallWire]
        /// On a `tool` turn: the call it answers, and the tool's name.
        public var toolCallID: String?
        public var name: String?

        public init(
            role: String, content: String, reasoning: String? = nil, toolCalls: [ToolCallWire] = [],
            toolCallID: String? = nil, name: String? = nil
        ) {
            self.role = role
            self.content = content
            self.reasoning = reasoning
            self.toolCalls = toolCalls
            self.toolCallID = toolCallID
            self.name = name
        }
    }

    /// How the model should use any attached tools.
    public enum ToolChoice: Sendable, Equatable {
        /// Model decides whether to call a tool or reply in text (the default).
        case auto
        /// Do not offer tools as callable for this turn, even if tools were sent.
        case none
        /// Require a call to at least one of the provided tools.
        case required
        /// Require a call to the named tool (only that tool is exposed to the model).
        case function(String)
    }

    public struct GenerationRequest: Sendable {
        /// The conversation. Given as `messages` (role and text) or as `turns` (with reasoning and tool calls).
        public let turns: [Turn]
        /// The conversation's roles and texts.
        public var messages: [(role: String, content: String)] { turns.map { ($0.role, $0.content) } }
        public let rawPrompt: String?
        /// Optional code infill suffix paired with `rawPrompt`.
        public let suffix: String?
        /// When `true` with `suffix`, uses Suffix-Prefix-Middle ordering instead of Prefix-Suffix-Middle.
        public let spmInfill: Bool
        public let maxTokens: Int
        public let temperature: Float
        public let topP: Float?
        public let topK: Int?
        public let minP: Float?
        public let typicalP: Float?
        public let topNSigma: Float?
        public let presencePenalty: Float
        public let frequencyPenalty: Float
        public let repetitionPenalty: Float
        public let dryMultiplier: Float
        public let dryBase: Float
        public let dryAllowedLength: Int
        public let seed: UInt64
        public let stopStrings: [String]
        public let logitBias: [Int: Float]
        public let jsonSchema: String?
        /// Optional regex pattern string enforced at the byte level via `RegexGrammar` (linear-time RE# derivatives).
        public let regexPattern: String?
        /// Optional llama.cpp GBNF recursive grammar (`root ::= ...`) enforced via `GBNFGrammar`.
        public let gbnfGrammar: String?
        public let tools: [ToolDefinitionWire]
        public let toolChoice: ToolChoice
        public let imageSources: [String]
        public let speculate: Bool
        public let continueFinalMessage: Bool
        public let thinking: ThinkingMode
        /// Most reasoning tokens before the block is closed for the model and it must answer; `nil` is no limit.
        /// Counted within ``maxTokens``, which still bounds the whole completion.
        public let thinkingBudget: Int?
        /// `nil`: no log-probabilities. Otherwise each generated token's, with this many likeliest alternatives
        /// (`StreamEvent.logprobs`, `GenerationResult.logprobs`). Decoding then runs one step a submission, without
        /// speculation.
        public let logprobs: Int?

        public init(
            messages: [(role: String, content: String)] = [],
            turns: [Turn] = [],
            rawPrompt: String? = nil,
            suffix: String? = nil,
            spmInfill: Bool = false,
            maxTokens: Int = 256,
            temperature: Float = 0.0,
            topP: Float? = nil,
            topK: Int? = nil,
            minP: Float? = nil,
            typicalP: Float? = nil,
            topNSigma: Float? = nil,
            presencePenalty: Float = 0,
            frequencyPenalty: Float = 0,
            repetitionPenalty: Float = 1,
            dryMultiplier: Float = 0,
            dryBase: Float = 1.75,
            dryAllowedLength: Int = 2,
            seed: UInt64 = 0,
            stopStrings: [String] = [],
            logitBias: [Int: Float] = [:],
            jsonSchema: String? = nil,
            regexPattern: String? = nil,
            gbnfGrammar: String? = nil,
            tools: [ToolDefinitionWire] = [],
            toolChoice: ToolChoice = .auto,
            imageSources: [String] = [],
            speculate: Bool = true,
            continueFinalMessage: Bool = false,
            thinking: ThinkingMode = .automatic,
            thinkingBudget: Int? = nil,
            logprobs: Int? = nil
        ) {
            self.turns = turns.isEmpty ? messages.map { Turn(role: $0.role, content: $0.content) } : turns
            self.rawPrompt = rawPrompt
            self.suffix = suffix
            self.spmInfill = spmInfill
            self.maxTokens = Swift.max(1, maxTokens)
            self.temperature = temperature
            self.topP = topP
            self.topK = topK
            self.minP = minP
            self.typicalP = typicalP
            self.topNSigma = topNSigma
            self.presencePenalty = presencePenalty
            self.frequencyPenalty = frequencyPenalty
            self.repetitionPenalty = repetitionPenalty
            self.dryMultiplier = dryMultiplier
            self.dryBase = dryBase
            self.dryAllowedLength = dryAllowedLength
            self.seed = seed
            self.stopStrings = stopStrings
            self.logitBias = logitBias
            self.jsonSchema = jsonSchema
            self.regexPattern = regexPattern
            self.gbnfGrammar = gbnfGrammar
            self.tools = tools
            self.toolChoice = toolChoice
            self.imageSources = imageSources
            self.speculate = speculate
            self.continueFinalMessage = continueFinalMessage
            self.thinking = thinking
            self.thinkingBudget = thinkingBudget.map { Swift.max(0, $0) }
            self.logprobs = logprobs.map { Swift.max(0, $0) }
        }

        /// The tools offered to the model after applying `toolChoice`.
        public var effectiveTools: [ToolDefinitionWire] {
            switch toolChoice {
                case .none: []
                case .auto, .required: tools
                case .function(let name): tools.filter { $0.function.name == name }
            }
        }
    }

    public struct GenerationResult: Sendable {
        /// The answer, without the reasoning that preceded it.
        public let text: String
        public let reasoning: String
        public let reasoningTokens: Int
        public let toolCalls: [ToolCallWire]
        public let promptTokens: Int
        public let cachedPromptTokens: Int
        public let completionTokens: Int
        public let finishReason: String
        public let durationSeconds: Double
        public let seed: UInt64
        /// Each generated token's log-probability, when the request asked (`GenerationRequest.logprobs`).
        public var logprobs: [TokenLogprobEntry] = []
    }

    public struct StreamEvent: Sendable {
        /// Answer text released by this step.
        public let piece: String
        /// Reasoning text released by this step, never repeated in ``piece``.
        public let reasoning: String
        public let isDone: Bool
        public let promptTokens: Int
        public let cachedPromptTokens: Int
        public let completionTokens: Int
        /// Of ``completionTokens``, those spent reasoning.
        public let reasoningTokens: Int
        public let finishReason: String?
        public let toolCalls: [ToolCallWire]
        /// Log-probabilities of tokens generated since the last event, when the request asked. They come in events of
        /// their own (empty `piece`), since text pieces do not map one to one onto tokens.
        public let logprobs: [TokenLogprobEntry]

        public init(
            piece: String, reasoning: String = "", isDone: Bool, promptTokens: Int,
            cachedPromptTokens: Int, completionTokens: Int, reasoningTokens: Int = 0,
            finishReason: String?, toolCalls: [ToolCallWire], logprobs: [TokenLogprobEntry] = []
        ) {
            self.logprobs = logprobs
            self.piece = piece
            self.reasoning = reasoning
            self.isDone = isDone
            self.promptTokens = promptTokens
            self.cachedPromptTokens = cachedPromptTokens
            self.completionTokens = completionTokens
            self.reasoningTokens = reasoningTokens
            self.finishReason = finishReason
            self.toolCalls = toolCalls
        }
    }
}
