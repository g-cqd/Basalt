import BasaltCore
import BasaltText
import Foundation
import Synchronization

/// Live HTTP continuous-batching wave scheduler: dynamically coalesces 2...8 concurrent `streamGenerate` / `generate`
/// requests on a `BasaltEngineSession` into weight-sharing `LanguageModel.logitsOfBatch` waves while keeping the
/// single-request fast path (chained decode + speculation) untouched when only one request is active.
extension BasaltEngineSession {
    final class CancellationFlag: Sendable {
        private let flag = Atomic<Bool>(false)
        var isCancelled: Bool { flag.load(ordering: .relaxed) }
        func cancel() { flag.store(true, ordering: .relaxed) }
    }

    final class LiveStreamItem {
        let request: GenerationRequest
        let prompt: [Int]
        let options: GenerationOptions
        let slotIndex: Int?
        let cache: any KeyValueCache
        let reusedPrefix: Int
        let checkpointAt: Int?
        let continuation: AsyncThrowingStream<StreamEvent, any Error>.Continuation
        let cancelled: CancellationFlag
        let startedAt: ContinuousClock.Instant
        let hasTools: Bool
        var prefilled: Bool
        var covered: Int
        var tokens: [Int]
        var emittedTokens: [Int]
        var rawAccumulated: String
        var answerText: String
        var reasoningTokens: Int
        var pendingUTF8: [UInt8]
        var splitter: ReasoningSplitter?
        var constraint: (any DecodingConstraint)?
        var generator: SeededGenerator
        var hitStop = false
        var hitBudget = false
        var done = false

        init(
            request: GenerationRequest, prompt: [Int], options: GenerationOptions,
            slotIndex: Int?, cache: any KeyValueCache, reusedPrefix: Int, checkpointAt: Int?,
            continuation: AsyncThrowingStream<StreamEvent, any Error>.Continuation,
            cancelled: CancellationFlag, startedAt: ContinuousClock.Instant,
            prefilled: Bool = false, covered: Int? = nil, tokens: [Int]? = nil,
            emittedTokens: [Int] = [], rawAccumulated: String = "", answerText: String = "",
            reasoningTokens: Int = 0, pendingUTF8: [UInt8] = [],
            splitter: ReasoningSplitter?,
            constraint: (any DecodingConstraint)? = nil
        ) {
            self.request = request
            self.prompt = prompt
            self.options = options
            self.slotIndex = slotIndex
            self.cache = cache
            self.reusedPrefix = reusedPrefix
            self.checkpointAt = checkpointAt
            self.continuation = continuation
            self.cancelled = cancelled
            self.startedAt = startedAt
            self.hasTools = !request.effectiveTools.isEmpty
            self.prefilled = prefilled
            self.covered = covered ?? reusedPrefix
            self.tokens = tokens ?? prompt
            self.emittedTokens = emittedTokens
            self.rawAccumulated = rawAccumulated
            self.answerText = answerText
            self.reasoningTokens = reasoningTokens
            self.pendingUTF8 = pendingUTF8
            self.splitter = splitter
            self.constraint = constraint
            self.generator = SeededGenerator(seed: options.seed)
        }
    }
}
