import BasaltCore
import BasaltText
import Foundation

/// Multi-request weight-sharing batch generation on `BasaltEngineSession`: runs `2...8` compatible requests
/// simultaneously through `LanguageModel.logitsOfBatch` so all active sequences share one model weight sweep per
/// token while each keeps its own KV/recurrent cache, sampling policy, seed, stop strings, reasoning splitter,
/// tool-call extraction, and optional log-probabilities.
extension BasaltEngineSession {
    /// Lazily compiles batched decode regions for widths `2...maxWidth` (clamped to `8`) over a Metal cache.
    func ensureBatchedDecodes(upTo width: Int) async {
        let cap = Swift.min(8, width)
        guard cap >= 2, metal != nil else { return }
        let missing = (2 ... cap).filter { model.compiledBatchedDecodes[$0] == nil }
        guard !missing.isEmpty else { return }
        guard let cache = slots.first?.cache ?? (try? makeCache()) else { return }
        let (prepared, _) = await model.preparingBatchedDecode(widths: missing, over: cache)
        model = prepared
    }

    /// Generates responses for `requests` using weight-sharing batched decode where supported (text requests without
    /// JSON schemas or thinking budgets, in waves of up to 8), falling back transparently to sequential `generate`
    /// otherwise. Results are returned in the same order as `requests`.
    public func generateBatch(_ requests: [GenerationRequest], maxBatchSize: Int = 8) async throws -> [GenerationResult]
    {
        guard requests.count > 1 else {
            if let single = requests.first { return [try await generate(single)] }
            return []
        }
        let canBatch = requests.allSatisfy { req in
            req.imageSources.isEmpty && req.jsonSchema == nil && req.regexPattern == nil && req.gbnfGrammar == nil
                && !steersReasoning(req, constraint: nil)
        }
        guard canBatch else {
            var results: [GenerationResult] = []
            results.reserveCapacity(requests.count)
            for req in requests { results.append(try await generate(req)) }
            return results
        }
        // Process in waves of at most 8 (the maximum compiled SkinnyGEMV batch width).
        var all: [GenerationResult] = []
        all.reserveCapacity(requests.count)
        var start = 0
        while start < requests.count {
            let end = Swift.min(start + Swift.min(8, Swift.max(1, maxBatchSize)), requests.count)
            let wave = try await runBatchWave(Array(requests[start ..< end]))
            all.append(contentsOf: wave)
            start = end
        }
        return all
    }

    private final class BatchItem {
        let request: GenerationRequest
        let prompt: [Int]
        let options: GenerationOptions
        let slotIndex: Int?
        let cache: any KeyValueCache
        let reusedPrefix: Int
        let checkpointAt: Int?
        var tokens: [Int]
        var emittedTokens: [Int] = []
        var answerPieces: [String] = []
        var reasoningPieces: [String] = []
        var reasoningTokens = 0
        var logprobs: [TokenLogprobEntry] = []
        var generator: SeededGenerator
        var pendingUTF8: [UInt8] = []
        var splitter: ReasoningSplitter?
        var finishReason = "length"
        var done = false
        var finishedAt: ContinuousClock.Instant?

        init(
            request: GenerationRequest, prompt: [Int], options: GenerationOptions,
            slotIndex: Int?, cache: any KeyValueCache, reusedPrefix: Int, checkpointAt: Int?,
            splitter: ReasoningSplitter?
        ) {
            self.request = request
            self.prompt = prompt
            self.options = options
            self.slotIndex = slotIndex
            self.cache = cache
            self.reusedPrefix = reusedPrefix
            self.checkpointAt = checkpointAt
            self.tokens = prompt
            self.generator = SeededGenerator(seed: options.seed)
            self.splitter = splitter
        }
    }

    private func runBatchWave(_ requests: [GenerationRequest]) async throws -> [GenerationResult] {
        await ensureBatchedDecodes(upTo: requests.count)
        let started = ContinuousClock.now

        // Acquire a cache per request (idle warm slot first; allocate a scratch cache if wave > slotCount).
        var items: [BatchItem] = []
        items.reserveCapacity(requests.count)
        defer {
            for item in items {
                if let slot = item.slotIndex { releaseSlot(slot) }
            }
        }
        for req in requests {
            let prompt = buildPromptTokens(for: req)
            let options = buildGenerationOptions(for: req, room: Swift.max(1, contextCapacity - prompt.count))
            let (slotIndex, cache, reused): (Int?, any KeyValueCache, Int)
            if let hit = try? acquireIdleSlotForBatch(for: prompt) {
                (slotIndex, cache, reused) = hit
            } else {
                (slotIndex, cache, reused) = (nil, try makeCache(), 0)
            }
            if prompt.count - reused >= 4 { await ensureCompiledPrefills(over: cache) }
            let checkpoint = slotIndex != nil ? prefixCheckpointPosition(for: req, prompt: prompt) : nil
            items.append(
                BatchItem(
                    request: req, prompt: prompt, options: options, slotIndex: slotIndex,
                    cache: cache, reusedPrefix: reused, checkpointAt: checkpoint,
                    splitter: reasoningSplitter(for: req)))
        }

        // Phase 1: Prefill each item's uncached prompt suffix and sample token 0.
        let arena = ScratchArena()
        for item in items {
            if Task.isCancelled {
                item.done = true
                continue
            }
            guard !item.prompt.isEmpty else {
                item.done = true
                item.finishReason = "stop"
                item.finishedAt = ContinuousClock.now
                continue
            }
            let logits = try await prefillItem(item, arena: arena)
            if !logits.isEmpty { consumeBatchStep(logits, item: item) } else { item.done = true }
            await Task.yield()
        }

        // Phase 2: Continuous weight-sharing wave decode until every item finishes.
        while !Task.isCancelled {
            let live = items.filter { !$0.done }
            if live.isEmpty { break }
            let stepTokens = live.map { $0.tokens[$0.tokens.count - 1] }
            let stepPositions = live.map { $0.tokens.count - 1 }
            let stepCaches: [any DecoderCache] = live.map(\.cache)
            let batchLogits = try model.logitsOfBatch(
                tokens: stepTokens, positions: stepPositions, caches: stepCaches)
            if live.count >= 2 { recordBatchedWave() }
            for (index, item) in live.enumerated() {
                consumeBatchStep(batchLogits[index], item: item)
            }
            await Task.yield()
        }

        let ended = ContinuousClock.now
        return items.map { finaliseBatchItem($0, started: started, ended: ended) }
    }

    private func finaliseBatchItem(
        _ item: BatchItem, started: ContinuousClock.Instant, ended: ContinuousClock.Instant
    ) -> GenerationResult {
        if !item.pendingUTF8.isEmpty {
            appendPiece(String(decoding: item.pendingUTF8, as: UTF8.self), to: item)
            item.pendingUTF8.removeAll()
        }
        if let tail = item.splitter?.finish() {
            if !tail.reasoning.isEmpty { item.reasoningPieces.append(tail.reasoning) }
            if !tail.content.isEmpty { item.answerPieces.append(tail.content) }
        }
        if let slot = item.slotIndex {
            recordResidentSequence(
                slotIndex: slot, prompt: item.prompt, emitted: item.emittedTokens, cache: item.cache)
        }
        let rawAnswer = item.answerPieces.joined()
        let tools = item.request.effectiveTools
        let calls = tools.isEmpty ? [] : Self.extractToolCalls(from: rawAnswer, tools: tools)
        let text = calls.isEmpty ? rawAnswer : ""
        let reason = calls.isEmpty ? item.finishReason : "tool_calls"
        let d = (item.finishedAt ?? ended) - started
        let sec = Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
        recordTelemetry(
            promptTokens: item.prompt.count, cachedPromptTokens: item.reusedPrefix,
            completionTokens: item.emittedTokens.count, durationSeconds: sec)
        return GenerationResult(
            text: text, reasoning: item.reasoningPieces.joined(), reasoningTokens: item.reasoningTokens,
            toolCalls: calls, promptTokens: item.prompt.count, cachedPromptTokens: item.reusedPrefix,
            completionTokens: item.emittedTokens.count, finishReason: reason,
            durationSeconds: sec, seed: item.request.seed, logprobs: item.logprobs)
    }

    /// Non-blocking idle slot acquisition (matching warm prefix or LRU idle slot); `nil` if all slots are busy.
    func acquireIdleSlotForBatch(
        for prompt: [Int]
    ) throws -> (slotIndex: Int, cache: any KeyValueCache, reusedPrefix: Int)? {
        if prompt.count > 1,
            let hit = model.architecture.hybrid == nil
                ? matchWarmRAMSlot(for: prompt) : matchCheckpointedSlot(for: prompt)
        {
            slots[hit.slotIndex].inUse = true
            return (hit.slotIndex, hit.cache, hit.reusedPrefixCount)
        }
        if let idle = slots.indices.filter({ !slots[$0].inUse }).min(by: { slots[$0].lastUsed < slots[$1].lastUsed }) {
            slots[idle].inUse = true
            slots[idle].cache.reset()
            slots[idle].tokens.removeAll(keepingCapacity: true)
            slots[idle].lastUsed = slotTick
            slotTick += 1
            return (idle, slots[idle].cache, 0)
        }
        guard slots.count < slotCount else { return nil }
        let cache = try makeCache()
        let index = slots.count
        slots.append(PrefixCacheSlot(cache: cache, tokens: [], lastUsed: slotTick, inUse: true))
        slotTick += 1
        return (index, cache, 0)
    }

    private func prefillItem(_ item: BatchItem, arena: ScratchArena) async throws -> [Float] {
        var covered = item.reusedPrefix
        var logits: [Float] = []
        let chunk = Swift.max(1, item.options.prefillChunk)
        while covered < item.prompt.count {
            if Task.isCancelled { return [] }
            var end = Swift.min(covered + chunk, item.prompt.count)
            if let mark = item.checkpointAt, covered < mark, mark < end { end = mark }
            logits = try model.logitsOfLastPosition(
                tokens: Array(item.prompt[covered ..< end]), positions: Array(covered ..< end),
                cache: item.cache, scratch: arena)
            covered = end
            if covered == item.checkpointAt {
                try (item.cache as? any RecurrentStateRewinding)?.savePrefixCheckpoint()
            }
            if covered < item.prompt.count { await Task.yield() }
        }
        return logits
    }

    private func consumeBatchStep(_ rawLogits: [Float], item: BatchItem) {
        var logits = rawLogits
        let opts = item.options
        opts.logitBias.apply(to: &logits)
        opts.penalties.apply(to: &logits, history: item.tokens)
        opts.dry.apply(to: &logits, history: item.tokens)
        opts.logitBias.enforceBans(on: &logits)
        let next = opts.policy.token(from: logits, using: &item.generator)
        item.tokens.append(next)
        if tokenizer.stopTokens.contains(next) {
            item.finishReason = "stop"
            item.done = true
            item.finishedAt = ContinuousClock.now
            return
        }
        if let top = opts.logprobs {
            item.logprobs.append(
                TokenLogprobEntry(TokenLogprob.of(next, in: rawLogits, top: top), tokenizer: tokenizer))
        }
        item.emittedTokens.append(next)
        item.pendingUTF8.append(contentsOf: tokenizer.tokenBytes(of: next, skipSpecial: true))
        let boundary = Self.completeUTF8PrefixLength(of: item.pendingUTF8)
        let piece = boundary > 0 ? String(decoding: item.pendingUTF8[..<boundary], as: UTF8.self) : ""
        if boundary > 0 { item.pendingUTF8.removeFirst(boundary) }
        if !piece.isEmpty { appendPiece(piece, to: item) }
        if !item.request.stopStrings.isEmpty {
            let joined = item.answerPieces.joined()
            for stop in item.request.stopStrings where !stop.isEmpty {
                if let range = joined.range(of: stop) {
                    item.answerPieces = [String(joined[..<range.lowerBound])]
                    item.finishReason = "stop"
                    item.done = true
                    item.finishedAt = ContinuousClock.now
                    return
                }
            }
        }
        if item.emittedTokens.count >= opts.maximumTokens {
            item.finishReason = "length"
            item.done = true
            item.finishedAt = ContinuousClock.now
        }
    }

    private func appendPiece(_ piece: String, to item: BatchItem) {
        if item.splitter != nil {
            let parts = item.splitter!.feed(piece)
            if !parts.reasoning.isEmpty {
                item.reasoningPieces.append(parts.reasoning)
                item.reasoningTokens += 1
            }
            if !parts.content.isEmpty { item.answerPieces.append(parts.content) }
        } else {
            item.answerPieces.append(piece)
        }
    }
}
