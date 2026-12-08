import BasaltCore
import BasaltText
import Foundation

/// How likely the model finds a given continuation of a prompt: the measurement weight-editing work steers by.
///
/// Sampled generation scores a model change with heavy noise — one sample per task left about ±10 points between two
/// prompt variants on 44 Swift tasks — while teacher forcing reads the probability the model gives each token of a
/// known-good answer, deterministically, in one pass. The prompt goes through the compiled prefill as for generation,
/// and so does the continuation (`LanguageModel.teacherForcedScores`): every row's logits score the next token.
extension BasaltEngineSession {
    public struct ScoredContinuation: Sendable {
        public let promptTokens: Int
        public let tokens: [Int]
        /// Each token's text, for reading which part of an answer the model doubts.
        public let pieces: [String]
        /// `log P(token | everything before it)`, natural log.
        public let logprobs: [Float]
        /// Whether each token is the model's single most likely next token.
        public let greedy: [Bool]

        public var sum: Float { logprobs.reduce(0, +) }
        public var mean: Float { logprobs.isEmpty ? 0 : sum / Float(logprobs.count) }
    }

    /// The prompt tokens `request` renders to, as generation and scoring use them.
    public func promptTokens(for request: GenerationRequest) -> [Int] {
        buildPromptTokens(for: request)
    }

    /// Scores `continuation` as the reply to `request`'s prompt — the chat template with its generation prompt, so with
    /// `thinking: .disabled` the reply is scored where the model would start answering.
    public func score(_ request: GenerationRequest, continuation: String) async throws -> ScoredContinuation {
        let prompt = buildPromptTokens(for: request)
        let tokens = tokenizer.encode(continuation, mappingAddedTokens: promptFormat.addedTokens)
        return try await score(prompt: prompt, continuation: tokens)
    }

    /// Scores continuation tokens after prompt tokens, both as given. `stepwise` feeds the continuation one decode step
    /// a token instead of in prefill batches: the reference the batched path is tested against.
    public func score(prompt: [Int], continuation: [Int], stepwise: Bool = false) async throws -> ScoredContinuation {
        guard !prompt.isEmpty, !continuation.isEmpty else {
            throw EngineError.shapeMismatch(expected: [1], actual: [Swift.min(prompt.count, continuation.count)])
        }
        guard prompt.count + continuation.count <= contextCapacity else {
            throw EngineError.shapeMismatch(
                expected: [contextCapacity], actual: [prompt.count + continuation.count])
        }
        let (slotIndex, cache, reusedPrefix) = try await acquireSlotForPrefix(prompt)
        defer { releaseSlot(slotIndex) }
        if prompt.count - reusedPrefix >= 4 {
            await ensureCompiledPrefills(over: cache)
        }
        let arena = ScratchArena()
        let logits = try model.logitsOfLastPosition(
            tokens: Array(prompt[reusedPrefix...]), positions: Array(reusedPrefix ..< prompt.count),
            cache: cache, scratch: arena)
        var scores = [LanguageModel.score(of: continuation[0], in: logits[...])]
        if stepwise {
            for (offset, token) in continuation.dropLast().enumerated() {
                try Task.checkCancellation()
                let next = try model.logitsOfLastPosition(
                    tokens: [token], positions: [prompt.count + offset], cache: cache, scratch: arena)
                scores.append(LanguageModel.score(of: continuation[offset + 1], in: next[...]))
            }
        } else if continuation.count > 1 {
            try Task.checkCancellation()
            scores += try model.teacherForcedScores(
                feeding: Array(continuation.dropLast()), from: prompt.count, targets: Array(continuation.dropFirst()),
                cache: cache, scratch: arena)
        }
        let logprobs = scores.map(\.logprob)
        let greedy = scores.map(\.isTop)
        // The last token was scored but never fed: the cache holds the prompt and all but it.
        recordResidentSequence(
            slotIndex: slotIndex, prompt: prompt, emitted: Array(continuation.dropLast()), cache: cache)
        return ScoredContinuation(
            promptTokens: prompt.count, tokens: continuation,
            pieces: continuation.map { tokenizer.decode([$0], skipSpecial: false) },
            logprobs: logprobs, greedy: greedy)
    }
}
