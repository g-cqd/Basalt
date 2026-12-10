import BasaltCore
import BasaltText
import Foundation
import Synchronization

extension BasaltEngineSession {
    struct LiveBatchState {
        var inFlightEligible = 0
        var joinRequested = false
        var items: [LiveStreamItem] = []
        var pumpRunning = false
    }

    /// Eligible for weight-sharing live continuous batching (text-only, Metal, multi-slot, including direct
    /// JSONSchema / RegexGrammar constraints when not steering reasoning; excludes multimodal, draft & ANE).
    func isEligibleForLiveBatch(_ request: GenerationRequest) -> Bool {
        let hasConstraint =
            (request.jsonSchema.map { !$0.isEmpty } ?? false)
            || (request.regexPattern.map { !$0.isEmpty } ?? false)
            || (request.gbnfGrammar.map { !$0.isEmpty } ?? false)
        let steers =
            hasConstraint && reasoningFormat != nil
            && (request.thinking == .enabled || request.thinking == .automatic)
        return slotCount > 1 && metal != nil && request.imageSources.isEmpty
            && !steers && request.thinkingBudget == nil && fullANE == nil
            && draftModel == nil && dflashDrafter == nil && dflash2Model == nil
    }

    /// Admits a newly arrived concurrent request directly into the live continuous-batching pump.
    func admitToLiveBatch(
        _ request: GenerationRequest,
        continuation: AsyncThrowingStream<StreamEvent, any Error>.Continuation,
        cancelled: CancellationFlag
    ) async throws {
        liveBatch.joinRequested = true
        let prompt = buildPromptTokens(for: request)
        guard !prompt.isEmpty else {
            continuation.yield(
                StreamEvent(
                    piece: "", isDone: true, promptTokens: 0, cachedPromptTokens: 0,
                    completionTokens: 0, finishReason: "stop", toolCalls: []))
            continuation.finish()
            return
        }
        let options = buildGenerationOptions(for: request, room: Swift.max(1, contextCapacity - prompt.count))
        let (slotIndex, cache, reused): (Int?, any KeyValueCache, Int)
        if let hit = try? acquireIdleSlotForBatch(for: prompt) {
            (slotIndex, cache, reused) = hit
        } else {
            (slotIndex, cache, reused) = (nil, try makeCache(), 0)
        }
        if prompt.count - reused >= 4 { await ensureCompiledPrefills(over: cache) }
        let constraint = try buildGrammarConstraint(
            schemaJSON: request.jsonSchema, regexPattern: request.regexPattern, gbnfGrammar: request.gbnfGrammar)
        let checkpoint = slotIndex != nil ? prefixCheckpointPosition(for: request, prompt: prompt) : nil
        let item = LiveStreamItem(
            request: request, prompt: prompt, options: options, slotIndex: slotIndex,
            cache: cache, reusedPrefix: reused, checkpointAt: checkpoint,
            continuation: continuation, cancelled: cancelled, startedAt: ContinuousClock.now,
            splitter: reasoningSplitter(for: request), constraint: constraint)
        liveBatch.items.append(item)
        await ensureLiveBatchPump()
    }

    /// Hands an already-prefilled single stream (at a cache-reconciled token boundary) into the live batch pump so it
    /// immediately shares weight sweeps with newly arrived concurrent peers.
    func handOffToLiveBatch(
        ctx: StreamRunContext, cache: any KeyValueCache, state: StreamState, cancelled: CancellationFlag
    ) async {
        let tokens = ctx.prompt + state.emittedTokens
        let item = LiveStreamItem(
            request: ctx.request, prompt: ctx.prompt, options: ctx.options, slotIndex: ctx.slotIndex,
            cache: cache, reusedPrefix: ctx.reusedPrefix, checkpointAt: ctx.checkpointAt,
            continuation: ctx.continuation, cancelled: cancelled, startedAt: ctx.startedAt,
            prefilled: true, covered: tokens.count, tokens: tokens,
            emittedTokens: state.emittedTokens, rawAccumulated: state.rawAccumulated,
            answerText: state.answerText, reasoningTokens: state.reasoningTokens,
            pendingUTF8: state.pendingUTF8, splitter: state.splitter)
        liveBatch.items.append(item)
        await ensureLiveBatchPump()
    }

    /// Whether `cache` holds exactly `expectedLength` tokens (safe boundary to hand off into `logitsOfBatch`).
    func isCacheReconciled(_ cache: any KeyValueCache, expectedLength: Int) -> Bool {
        guard cache.length(ofLayer: 0) == expectedLength else { return false }
        if model.architecture.hybrid != nil {
            return (cache as? any RecurrentStateRewinding)?.statePosition == expectedLength
        }
        return true
    }

    private func ensureLiveBatchPump() async {
        guard !liveBatch.pumpRunning else { return }
        liveBatch.pumpRunning = true
        defer {
            liveBatch.pumpRunning = false
            if liveBatch.items.isEmpty { liveBatch.joinRequested = false }
        }
        let arena = ScratchArena()
        while !liveBatch.items.isEmpty {
            // 1. Reap any items cancelled while waiting.
            pruneCompletedLiveItems()
            if liveBatch.items.isEmpty { break }

            // 2. Prefill one unprefilled item (chunked with yields so peers aren't starved).
            if let unprefilled = liveBatch.items.first(where: { !$0.prefilled && !$0.done }) {
                do {
                    try await prefillLiveItem(unprefilled, arena: arena)
                } catch {
                    failLiveItem(unprefilled, error: error)
                }
                pruneCompletedLiveItems()
                continue
            }

            // 3. Decode-first wave: pack up to 8 live prefilled items into one `logitsOfBatch` weight sweep.
            let live = Array(liveBatch.items.filter { $0.prefilled && !$0.done }.prefix(8))
            guard !live.isEmpty else { break }
            if live.count >= 2 { await ensureBatchedDecodes(upTo: live.count) }
            do {
                let batchLogits = try model.logitsOfBatch(
                    tokens: live.map { $0.tokens[$0.tokens.count - 1] },
                    positions: live.map { $0.tokens.count - 1 },
                    caches: live.map(\.cache))
                if live.count >= 2 { recordBatchedWave() }
                for (idx, item) in live.enumerated() {
                    if item.cancelled.isCancelled {
                        item.done = true
                        continue
                    }
                    try stepLiveItem(item, rawLogits: batchLogits[idx])
                }
            } catch {
                for item in live { failLiveItem(item, error: error) }
            }
            pruneCompletedLiveItems()
            await Task.yield()
        }
    }

    private func prefillLiveItem(_ item: LiveStreamItem, arena: ScratchArena) async throws {
        let chunk = Swift.max(1, item.options.prefillChunk)
        var logits: [Float] = []
        while item.covered < item.prompt.count {
            if item.cancelled.isCancelled {
                item.done = true
                return
            }
            var end = Swift.min(item.covered + chunk, item.prompt.count)
            if let mark = item.checkpointAt, item.covered < mark, mark < end { end = mark }
            logits = try model.logitsOfLastPosition(
                tokens: Array(item.prompt[item.covered ..< end]), positions: Array(item.covered ..< end),
                cache: item.cache, scratch: arena)
            item.covered = end
            if item.covered == item.checkpointAt {
                try (item.cache as? any RecurrentStateRewinding)?.savePrefixCheckpoint()
            }
            if item.covered < item.prompt.count { await Task.yield() }
        }
        item.prefilled = true
        if !logits.isEmpty { try stepLiveItem(item, rawLogits: logits) } else { item.done = true }
    }

    private func stepLiveItem(_ item: LiveStreamItem, rawLogits: [Float]) throws {
        var logits = rawLogits
        let opts = item.options
        opts.logitBias.apply(to: &logits)
        opts.penalties.apply(to: &logits, history: item.tokens)
        opts.dry.apply(to: &logits, history: item.tokens)
        opts.logitBias.enforceBans(on: &logits)
        if let active = item.constraint { try active.mask(&logits) }
        let next = opts.policy.token(from: logits, using: &item.generator)
        item.tokens.append(next)
        if tokenizer.stopTokens.contains(next) {
            item.hitStop = true
            item.done = true
            return
        }
        try item.constraint?.advance(to: next)
        let logprob = opts.logprobs.map { TokenLogprob.of(next, in: rawLogits, top: $0) }
        let (keepGoing, piece) = Self.processEmittedToken(
            next, tokenizer: tokenizer, stopStrings: item.request.stopStrings,
            rawAccumulated: &item.rawAccumulated, pendingUTF8: &item.pendingUTF8,
            emittedTokens: &item.emittedTokens)
        if !piece.isEmpty { emitLivePiece(piece, for: item) }
        if let logprob {
            item.continuation.yield(
                StreamEvent(
                    piece: "", isDone: false, promptTokens: item.prompt.count,
                    cachedPromptTokens: item.reusedPrefix, completionTokens: item.emittedTokens.count,
                    finishReason: nil, toolCalls: [],
                    logprobs: [TokenLogprobEntry(logprob, tokenizer: tokenizer)]))
        }
        if !keepGoing || item.constraint?.isComplete == true {
            item.hitStop = true
            item.done = true
        } else if item.emittedTokens.count >= opts.maximumTokens {
            item.hitBudget = true
            item.done = true
        }
    }

    private func emitLivePiece(_ piece: String, for item: LiveStreamItem) {
        if item.splitter != nil {
            let delta = item.splitter!.feed(piece)
            if !delta.reasoning.isEmpty { item.reasoningTokens += 1 }
            if !delta.content.isEmpty { item.answerText += delta.content }
            let out = item.hasTools ? "" : delta.content
            if !delta.reasoning.isEmpty || !out.isEmpty {
                item.continuation.yield(
                    StreamEvent(
                        piece: out, reasoning: delta.reasoning, isDone: false,
                        promptTokens: item.prompt.count, cachedPromptTokens: item.reusedPrefix,
                        completionTokens: item.emittedTokens.count, reasoningTokens: item.reasoningTokens,
                        finishReason: nil, toolCalls: []))
            }
        } else if !item.hasTools {
            item.continuation.yield(
                StreamEvent(
                    piece: piece, isDone: false, promptTokens: item.prompt.count,
                    cachedPromptTokens: item.reusedPrefix, completionTokens: item.emittedTokens.count,
                    finishReason: nil, toolCalls: []))
        }
    }

    private func pruneCompletedLiveItems() {
        var remaining: [LiveStreamItem] = []
        for item in liveBatch.items {
            if item.done || item.cancelled.isCancelled {
                finishLiveItem(item)
            } else {
                remaining.append(item)
            }
        }
        liveBatch.items = remaining
    }

    private func finishLiveItem(_ item: LiveStreamItem) {
        if let slot = item.slotIndex {
            recordResidentSequence(
                slotIndex: slot, prompt: item.prompt, emitted: item.emittedTokens, cache: item.cache)
            releaseSlot(slot)
        }
        if item.cancelled.isCancelled {
            item.continuation.finish()
            return
        }
        if !item.pendingUTF8.isEmpty {
            let tail = String(decoding: item.pendingUTF8, as: UTF8.self)
            item.pendingUTF8.removeAll()
            item.rawAccumulated += tail
            emitLivePiece(tail, for: item)
        }
        if let tail = item.splitter?.finish() {
            if !tail.reasoning.isEmpty { item.reasoningTokens += 1 }
            if !tail.content.isEmpty { item.answerText += tail.content }
            let out = item.hasTools ? "" : tail.content
            if !tail.reasoning.isEmpty || !out.isEmpty {
                item.continuation.yield(
                    StreamEvent(
                        piece: out, reasoning: tail.reasoning, isDone: false,
                        promptTokens: item.prompt.count, cachedPromptTokens: item.reusedPrefix,
                        completionTokens: item.emittedTokens.count, reasoningTokens: item.reasoningTokens,
                        finishReason: nil, toolCalls: []))
            }
        }
        let answer = item.splitter == nil ? item.rawAccumulated : item.answerText
        let calls = item.hasTools ? Self.extractToolCalls(from: answer, tools: item.request.effectiveTools) : []
        let finalText = item.hasTools ? Self.stripToolCallTags(from: answer) : ""
        if item.hasTools, !finalText.isEmpty {
            item.continuation.yield(
                StreamEvent(
                    piece: finalText, isDone: false, promptTokens: item.prompt.count,
                    cachedPromptTokens: item.reusedPrefix, completionTokens: item.emittedTokens.count,
                    finishReason: nil, toolCalls: []))
        }
        let reason = !calls.isEmpty ? "tool_calls" : (item.hitBudget ? "length" : "stop")
        let elapsed = ContinuousClock.now - item.startedAt
        recordTelemetry(
            promptTokens: item.prompt.count, cachedPromptTokens: item.reusedPrefix,
            completionTokens: item.emittedTokens.count,
            durationSeconds: Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18)
        item.continuation.yield(
            StreamEvent(
                piece: "", isDone: true, promptTokens: item.prompt.count,
                cachedPromptTokens: item.reusedPrefix, completionTokens: item.emittedTokens.count,
                reasoningTokens: item.reasoningTokens, finishReason: reason, toolCalls: calls))
        item.continuation.finish()
    }

    private func failLiveItem(_ item: LiveStreamItem, error: any Error) {
        item.done = true
        if let slot = item.slotIndex { releaseSlot(slot) }
        item.continuation.finish(throwing: error)
    }
}
