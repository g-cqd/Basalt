public import Foundation
public import FoundationModels

/// Apple `FoundationModels.LanguageModel` backed by Basalt's local Apple Silicon inference engine.
///
/// Pass a `BasaltLanguageModel` directly into Apple's `FoundationModels.LanguageModelSession` to use the
/// exact Apple Foundation Models API surface (`respond(to:)`, `respond(to:generating:)`,
/// `streamResponse(to:)`, `@Generable`, `@Guide`, `Tool`, `Transcript`, `DynamicInstructions`, `Profile`,
/// `prewarm(promptPrefix:)`) backed by any local GGUF model running on Metal/AMX/ANE via Basalt:
///
/// ```swift
/// import FoundationModels
/// import BasaltFoundationModels
///
/// let model = BasaltLanguageModel(modelURL: URL(fileURLWithPath: "/path/to/model.gguf"))
/// let session = LanguageModelSession(model: model, tools: [MyTool()])
/// let reply = try await session.respond(to: "Summarize this", generating: Summary.self)
/// ```
public struct BasaltLanguageModel: FoundationModels.LanguageModel, Hashable, Sendable {
    public typealias Executor = BasaltLanguageModelExecutor

    /// Configuration forwarded to `BasaltLanguageModelExecutor` (cached by Foundation Models per unique value).
    public struct Configuration: Hashable, Sendable {
        public let modelURL: URL
        public let contextCapacity: Int
        public let preferMetal: Bool
        public let cacheBudgetBytes: Int
        /// Whether a reasoning model thinks (`enable_thinking`); `nil` keeps its template's default. On schema-guided
        /// requests with thinking on, the model reasons freely first (streamed into `Transcript.Entry.reasoning`) and
        /// the JSON grammar constraint engages once the reasoning block closes.
        public let thinking: Bool?
        /// Optional cap on reasoning tokens before closing the reasoning block so the model writes its answer.
        public let thinkingBudget: Int?
        /// Lock the model file in memory (`mlock`) at load, so a busy machine cannot evict weights between tokens.
        /// Counts against `vm.user_wire_limit`; loading fails with `EngineError.cannotLockMemory` if it does not fit.
        public let lockWeights: Bool

        public init(
            modelURL: URL,
            contextCapacity: Int = 4096,
            preferMetal: Bool = true,
            cacheBudgetBytes: Int = 512 << 20,
            thinking: Bool? = nil,
            thinkingBudget: Int? = nil,
            lockWeights: Bool = false
        ) {
            self.modelURL = modelURL
            self.contextCapacity = contextCapacity
            self.preferMetal = preferMetal
            self.cacheBudgetBytes = cacheBudgetBytes
            self.thinking = thinking
            self.thinkingBudget = thinkingBudget.map { Swift.max(0, $0) }
            self.lockWeights = lockWeights
        }
    }

    public let configuration: Configuration

    public init(configuration: Configuration) {
        self.configuration = configuration
    }

    public init(
        modelURL: URL,
        contextCapacity: Int = 4096,
        preferMetal: Bool = true,
        cacheBudgetBytes: Int = 512 << 20
    ) {
        self.configuration = Configuration(
            modelURL: modelURL,
            contextCapacity: contextCapacity,
            preferMetal: preferMetal,
            cacheBudgetBytes: cacheBudgetBytes)
    }

    public init(
        path: String,
        contextCapacity: Int = 4096,
        preferMetal: Bool = true,
        cacheBudgetBytes: Int = 512 << 20
    ) {
        self.init(
            modelURL: URL(fileURLWithPath: path),
            contextCapacity: contextCapacity,
            preferMetal: preferMetal,
            cacheBudgetBytes: cacheBudgetBytes)
    }

    /// Declares Basalt's supported capabilities to `FoundationModels.LanguageModelSession`:
    /// - `.guidedGeneration`: enforced byte-for-byte with Basalt's `JSONGrammar` XGrammar bitset constraint.
    /// - `.toolCalling`: parses `<tool_call>{...}</tool_call>` blocks into `Transcript.ToolCalls` events.
    /// - `.reasoning`: routes `<think>...</think>` blocks into `Transcript.Entry.reasoning` events.
    public var capabilities: LanguageModelCapabilities {
        LanguageModelCapabilities([.guidedGeneration, .toolCalling, .reasoning])
    }

    public var executorConfiguration: Configuration { configuration }
}
