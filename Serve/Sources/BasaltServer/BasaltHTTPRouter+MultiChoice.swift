import AemiJSON
import BasaltEngine
import Foundation
import HTTPCore
import HTTPServer

/// Multi-choice (`n > 1`) helpers for OpenAI chat and legacy completions. Choices after index 0 derive distinct seeds
/// (`base &+ UInt64(index)`) so sampled completions diverge while remaining deterministic, and automatically reuse the
/// prompt cached by choice 0.
/// Shared identity fields stamped on every SSE chunk of a streaming OpenAI completion.
struct OpenAISSEContext: Sendable {
    let id: String
    let created: Int
    let modelID: String
    let count: Int
    let includeUsage: Bool
}

extension BasaltHTTPRouter {
    /// Clamps OpenAI's `n` to `1 ... 16`.
    static func choiceCount(for n: Int?) -> Int {
        Swift.min(16, Swift.max(1, n ?? 1))
    }

    /// Returns `base` with a choice-specific seed for `index > 0`.
    static func requestForChoice(
        _ base: BasaltEngineSession.GenerationRequest, index: Int
    ) -> BasaltEngineSession.GenerationRequest {
        guard index > 0 else { return base }
        return BasaltEngineSession.GenerationRequest(
            turns: base.turns, rawPrompt: base.rawPrompt, suffix: base.suffix, spmInfill: base.spmInfill,
            maxTokens: base.maxTokens, temperature: base.temperature,
            topP: base.topP, topK: base.topK, minP: base.minP, typicalP: base.typicalP, topNSigma: base.topNSigma,
            presencePenalty: base.presencePenalty, frequencyPenalty: base.frequencyPenalty,
            repetitionPenalty: base.repetitionPenalty, dryMultiplier: base.dryMultiplier, dryBase: base.dryBase,
            dryAllowedLength: base.dryAllowedLength, seed: base.seed &+ UInt64(index),
            stopStrings: base.stopStrings, logitBias: base.logitBias, jsonSchema: base.jsonSchema,
            regexPattern: base.regexPattern, gbnfGrammar: base.gbnfGrammar,
            tools: base.tools, toolChoice: base.toolChoice, imageSources: base.imageSources,
            speculate: base.speculate, continueFinalMessage: base.continueFinalMessage,
            thinking: base.thinking, thinkingBudget: base.thinkingBudget, logprobs: base.logprobs)
    }

    static func generateChatChoices(
        session: BasaltEngineSession, request: BasaltEngineSession.GenerationRequest, count: Int
    ) async throws -> (choices: [ChatCompletionChoice], usage: UsageStats) {
        let requests = (0 ..< count).map { requestForChoice(request, index: $0) }
        let results =
            count > 1 ? try await session.generateBatch(requests) : [try await session.generate(requests[0])]
        var choices: [ChatCompletionChoice] = []
        var promptTokens = 0
        var cachedTokens = 0
        var completionTokens = 0
        var reasoningTokens = 0
        for (index, result) in results.enumerated() {
            if index == 0 {
                promptTokens = result.promptTokens
                cachedTokens = result.cachedPromptTokens
            }
            completionTokens += result.completionTokens
            reasoningTokens += result.reasoningTokens
            let message = ChatMessage(
                role: "assistant",
                content: result.text.isEmpty && !result.toolCalls.isEmpty ? nil : result.text,
                tool_calls: result.toolCalls.isEmpty ? nil : result.toolCalls,
                reasoning_content: result.reasoning.isEmpty ? nil : result.reasoning)
            choices.append(
                ChatCompletionChoice(
                    index: index, message: message, finish_reason: result.finishReason,
                    logprobs: request.logprobs == nil ? nil : ChatLogprobs(result.logprobs)))
        }
        let usage = UsageStats(
            prompt_tokens: promptTokens, completion_tokens: completionTokens,
            total_tokens: promptTokens + completionTokens, cached_prefix_tokens: cachedTokens,
            reasoning_tokens: reasoningTokens)
        return (choices, usage)
    }

    static func generateTextChoices(
        session: BasaltEngineSession, request: BasaltEngineSession.GenerationRequest, count: Int
    ) async throws -> (choices: [TextCompletionChoice], usage: UsageStats) {
        let requests = (0 ..< count).map { requestForChoice(request, index: $0) }
        let results =
            count > 1 ? try await session.generateBatch(requests) : [try await session.generate(requests[0])]
        var choices: [TextCompletionChoice] = []
        var promptTokens = 0
        var cachedTokens = 0
        var completionTokens = 0
        for (index, result) in results.enumerated() {
            if index == 0 {
                promptTokens = result.promptTokens
                cachedTokens = result.cachedPromptTokens
            }
            completionTokens += result.completionTokens
            choices.append(
                TextCompletionChoice(
                    index: index, text: result.text, finish_reason: result.finishReason,
                    reasoning_content: result.reasoning.isEmpty ? nil : result.reasoning,
                    logprobs: request.logprobs == nil ? nil : TextLogprobs(result.logprobs)))
        }
        let usage = UsageStats(
            prompt_tokens: promptTokens, completion_tokens: completionTokens,
            total_tokens: promptTokens + completionTokens, cached_prefix_tokens: cachedTokens)
        return (choices, usage)
    }

    /// Merges `count` concurrent `session.streamGenerate` streams (distinct seeds `seed + index`) into one
    /// ordered event stream so `n > 1` SSE responses automatically coalesce into weight-sharing decode waves.
    static func streamChoices(
        session: BasaltEngineSession,
        request: BasaltEngineSession.GenerationRequest,
        count: Int
    ) -> AsyncThrowingStream<(index: Int, event: BasaltEngineSession.StreamEvent), any Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    try await withThrowingTaskGroup(of: Void.self) { group in
                        for index in 0 ..< count {
                            let choiceReq = requestForChoice(request, index: index)
                            group.addTask {
                                for try await event in session.streamGenerate(choiceReq) {
                                    continuation.yield((index, event))
                                }
                            }
                        }
                        try await group.waitForAll()
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}
