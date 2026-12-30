import BasaltCore
import BasaltMetal
import BasaltStructured
import Foundation

#if ANE
    import BasaltANE
#endif

extension BasaltEngineSession {
    struct StreamRunContext {
        let slotIndex: Int
        let prompt: [Int]
        let reusedPrefix: Int
        let request: GenerationRequest
        let options: GenerationOptions
        let constraint: (any DecodingConstraint)?
        let hasTools: Bool
        let continuation: AsyncThrowingStream<StreamEvent, any Error>.Continuation
        /// What a spent thinking budget appends; empty for a model that does not reason.
        var reasoningCloseTokens: [Int] = []
        /// The reasoning block's opening tag, which a schema leaves allowed before the block opens.
        var reasoningOpenToken: Int?
        /// The prompt position where the stream saves the cache's prefix checkpoint (hybrid models).
        var checkpointAt: Int?
        var startedAt: ContinuousClock.Instant = ContinuousClock.now
    }

    struct StreamState {
        var rawAccumulated = ""
        var pendingUTF8: [UInt8] = []
        var emittedTokens: [Int] = []
        var hitStop = false
        var hitBudget = false
        /// Present when the model reasons: separates the reasoning from the answer as text arrives.
        var splitter: ReasoningSplitter?
        /// The answer so far, without the reasoning; used in place of `rawAccumulated` when `splitter` is set.
        var answerText = ""
        var reasoningTokens = 0
        var closedByBudget = false
    }

    func executeStream(
        _ request: GenerationRequest,
        continuation: AsyncThrowingStream<StreamEvent, any Error>.Continuation,
        cancelled: CancellationFlag = CancellationFlag()
    ) async throws {
        guard !isUnloaded else {
            throw EngineError.unsupportedOperation(
                backend: "engine", operation: "Session has been unloaded.")
        }
        let batchEligible = isEligibleForLiveBatch(request)
        if batchEligible, liveBatch.inFlightEligible > 0 || !liveBatch.items.isEmpty {
            try await admitToLiveBatch(request, continuation: continuation, cancelled: cancelled)
            return
        }
        if batchEligible { liveBatch.inFlightEligible += 1 }
        defer { if batchEligible { liveBatch.inFlightEligible -= 1 } }
        let prompt = buildPromptTokens(for: request)
        guard !prompt.isEmpty else {
            continuation.yield(
                StreamEvent(
                    piece: "", isDone: true, promptTokens: 0, cachedPromptTokens: 0,
                    completionTokens: 0, finishReason: "stop", toolCalls: []))
            continuation.finish()
            return
        }

        let constraint = try buildGrammarConstraint(
            schemaJSON: request.jsonSchema, regexPattern: request.regexPattern, gbnfGrammar: request.gbnfGrammar)
        let options = buildGenerationOptions(
            for: request, room: Swift.max(1, contextCapacity - prompt.count))
        let (slotIndex, cache, reusedPrefix) = try await acquireSlotForPrefix(prompt)
        var handedOffToBatch = false
        defer { if !handedOffToBatch { releaseSlot(slotIndex) } }
        if prompt.count - reusedPrefix >= 4 {
            await ensureCompiledPrefills(over: cache)
        }
        let ctx = StreamRunContext(
            slotIndex: slotIndex, prompt: prompt, reusedPrefix: reusedPrefix, request: request,
            options: options, constraint: constraint, hasTools: !request.effectiveTools.isEmpty,
            continuation: continuation, reasoningCloseTokens: reasoningCloseTokens,
            reasoningOpenToken: reasoningFormat.flatMap { tokenizer.tokenID(for: $0.openTag) },
            checkpointAt: prefixCheckpointPosition(for: request, prompt: prompt))
        let canZeroBandwidthSpec = canUseZeroBandwidthSpec(
            request: request, options: options, constraint: constraint, cache: cache)

        var state = StreamState(splitter: reasoningSplitter(for: request))
        var reportedCached = 0

        if !request.imageSources.isEmpty {
            try runMultimodalStream(ctx: ctx, cache: cache, state: &state)
        } else if steersReasoning(request, constraint: constraint) {
            reportedCached = reusedPrefix
            try await runPrefixReusingDecode(ctx: ctx, cache: cache, state: &state)
            state.hitBudget = !state.hitStop && state.emittedTokens.count >= ctx.options.maximumTokens
            recordResidentSequence(
                slotIndex: ctx.slotIndex, prompt: ctx.prompt, emitted: state.emittedTokens, cache: cache)
        } else if let handled = try maybeRunFullANE(
            ctx: ctx, request: request, constraint: constraint, cache: cache, state: &state)
        {
            reportedCached = handled
        } else if let dflash2 = dflash2Model, request.speculate, request.logprobs == nil, constraint == nil,
            !options.penalties.isActive, !options.logitBias.isActive, !options.dry.isActive,
            model.architecture.hybrid == nil
        {
            reportedCached = try await runDFlash2Speculation(
                dflash2: dflash2, ctx: ctx, cache: cache, state: &state)
        } else if var drafter = dflashDrafter, request.speculate, request.logprobs == nil, constraint == nil,
            isGreedyUnmodified(options),
            model.architecture.hybrid == nil || (cache is any RecurrentStateRewinding)
        {
            reportedCached = reusedPrefix
            try await runDFlashSpeculation(
                drafter: &drafter, ctx: ctx, cache: cache, state: &state)
        } else if let draft = draftModel, request.speculate, request.logprobs == nil, constraint == nil,
            model.architecture.hybrid == nil, !options.penalties.isActive,
            !options.logitBias.isActive, !options.dry.isActive
        {
            try await runCrossModelSpeculation(draft: draft, ctx: ctx, cache: cache, state: &state)
        } else if canZeroBandwidthSpec {
            reportedCached = reusedPrefix
            try await runZeroBandwidthSpeculation(ctx: ctx, cache: cache, state: &state)
        } else {
            reportedCached = ctx.reusedPrefix
            handedOffToBatch = try await runStandardStream(
                ctx: ctx, cache: cache, state: &state, batchEligible: batchEligible, cancelled: cancelled)
        }

        if !handedOffToBatch { finishStream(ctx: ctx, cachedCount: reportedCached, state: state) }
    }

    private func canUseZeroBandwidthSpec(
        request: GenerationRequest, options: GenerationOptions,
        constraint: (any DecodingConstraint)?, cache: any KeyValueCache
    ) -> Bool {
        let hasKVSharedPruning =
            model.support.kvOwnerLayerCount > 0
            && model.support.kvOwnerLayerCount < model.layerCount
        return request.speculate && request.logprobs == nil && !liveBatch.joinRequested
            && (constraint == nil || constraint is GrammarConstraint<JSONGrammar>)
            && isGreedyUnmodified(options)
            && (!hasKVSharedPruning || constraint != nil)
            && (model.architecture.hybrid == nil || (cache is any RecurrentStateRewinding))
            && draftModel == nil
    }

    private func runDFlash2Speculation(
        dflash2: DFlash2Model,
        ctx: StreamRunContext,
        cache: any KeyValueCache,
        state: inout StreamState
    ) async throws -> Int {
        let taps = dflash2.metadata.targetLayers
        let blockW = dflash2.metadata.blockSize
        let needsVerifyCompile =
            model.compiledPrefills[blockW] == nil
            || !Set(taps).isSubset(of: Set(model.compiledPrefills[blockW]?.capturedLayers ?? []))
        if needsVerifyCompile {
            let preLoraScales = loraRegistry.map(\.scale)
            let preCompiledKeys = Set(model.compiledPrefills.keys)
            let preBatchedKeys = Set(model.compiledBatchedDecodes.keys)
            let prePreparedPrefills = preparedPrefillWidths
            let (prepared, _) = await model.preparingPrefill(
                widths: [blockW], over: cache, captureLayerInputs: taps)
            guard !isUnloaded else {
                throw EngineError.unsupportedOperation(
                    backend: "engine", operation: "Session has been unloaded.")
            }
            let stillNeedsCompile =
                model.compiledPrefills[blockW] == nil
                || !Set(taps).isSubset(of: Set(model.compiledPrefills[blockW]?.capturedLayers ?? []))
            let modelUnchanged =
                loraRegistry.map(\.scale) == preLoraScales
                && Set(model.compiledPrefills.keys) == preCompiledKeys
                && Set(model.compiledBatchedDecodes.keys) == preBatchedKeys
                && preparedPrefillWidths == prePreparedPrefills
            if stillNeedsCompile, modelUnchanged {
                model = prepared
            }
        }
        let draftCache: any KeyValueCache
        var sharedPrefix = 0
        if let reusable = reusableDFlash2Cache {
            let draftMatch = zip(dflash2ResidentTokens, ctx.prompt).prefix(while: ==).count
            let bounded = Swift.min(
                Swift.min(ctx.reusedPrefix, draftMatch),
                Swift.min(reusable.length(ofLayer: 0), Swift.max(ctx.prompt.count - 1, 0)))
            if bounded > 0 {
                try cache.truncate(toPosition: bounded)
                try reusable.truncate(toLength: bounded)
                sharedPrefix = bounded
            } else {
                cache.reset()
                reusable.reset()
            }
            draftCache = reusable
        } else {
            cache.reset()
            let dShape = try dflash2.cacheShape(capacity: contextCapacity, storage: .none(.float16))
            draftCache = try InMemoryKeyValueCache(shape: dShape)
        }
        let tok = self.tokenizer
        var localState = state
        _ = try DFlash2SpeculativeRunner.generate(
            prompt: ctx.prompt, options: ctx.options, target: model, dflash: dflash2,
            targetCache: cache, draftCache: draftCache, cachedPrefixCount: sharedPrefix
        ) { token in
            if Task.isCancelled { return false }
            return Self.consumeToken(
                token, tokenizer: tok, ctx: ctx, cachedCount: sharedPrefix, state: &localState)
        }
        state = localState
        state.hitBudget = !state.hitStop && state.emittedTokens.count >= ctx.options.maximumTokens
        let combined = ctx.prompt + state.emittedTokens
        let draftResident = Swift.min(draftCache.length(ofLayer: 0), combined.count)
        dflash2ResidentTokens = Array(combined.prefix(draftResident))
        recordResidentSequence(
            slotIndex: ctx.slotIndex, prompt: ctx.prompt, emitted: state.emittedTokens, cache: cache)
        return sharedPrefix
    }

    private func runDFlashSpeculation(
        drafter: inout DFlashBlockHeadDrafter,
        ctx: StreamRunContext,
        cache: any KeyValueCache,
        state: inout StreamState
    ) async throws {
        await ensureSpeculativePrefills(over: cache)
        let decoder = DFlashSpeculativeDecoder(target: model)
        let tok = self.tokenizer
        var localState = state
        _ = try decoder.generateGreedy(
            prompt: ctx.prompt, maximumTokens: ctx.options.maximumTokens, cache: cache,
            drafter: &drafter, cachedPrefixCount: ctx.reusedPrefix,
            stopTokens: ctx.options.stopTokens
        ) { token in
            if Task.isCancelled { return false }
            return Self.consumeToken(
                token, tokenizer: tok, ctx: ctx, cachedCount: ctx.reusedPrefix, state: &localState)
        }
        state = localState
        state.hitBudget = !state.hitStop && state.emittedTokens.count >= ctx.options.maximumTokens
        recordResidentSequence(
            slotIndex: ctx.slotIndex, prompt: ctx.prompt, emitted: state.emittedTokens, cache: cache)
    }

    private func runCrossModelSpeculation(
        draft: LanguageModel,
        ctx: StreamRunContext,
        cache: any KeyValueCache,
        state: inout StreamState
    ) async throws {
        await ensureSpeculativePrefills(over: cache)
        cache.reset()
        let draftCache = try makeOrReuseDraftCache(for: draft)
        let policy = DraftLengthPolicy(
            maximumDraftLength: 6, targetFixedCost: 10, targetMarginalCost: 0.5, draftCost: 2)
        let decoder = try SpeculativeDecoder(
            draft: draft, target: model, policy: ctx.options.policy, draftLength: policy)
        let specResult = try decoder.generate(
            prompt: ctx.prompt, maximumTokens: ctx.options.maximumTokens,
            draftCache: draftCache, targetCache: cache, seed: ctx.options.seed,
            stopTokens: ctx.options.stopTokens)
        for token in specResult.tokens
        where !Self.consumeToken(
            token, tokenizer: tokenizer, ctx: ctx, cachedCount: 0, state: &state)
        {
            break
        }
        state.hitBudget = !state.hitStop && state.emittedTokens.count >= ctx.options.maximumTokens
    }

    private func runZeroBandwidthSpeculation(
        ctx: StreamRunContext,
        cache: any KeyValueCache,
        state: inout StreamState
    ) async throws {
        await ensureSpeculativePrefills(over: cache)
        let decoder = try ZeroBandwidthSpeculativeDecoder(target: model)
        let isHybrid = model.architecture.hybrid != nil
        let suffix = SuffixDrafter(
            minMatchLength: isHybrid ? 3 : 2, maxMatchLength: 16,
            lengthMultiplier: isHybrid ? 1.5 : 2.0)
        let tok = self.tokenizer
        let specOptions = ZeroBandwidthSpeculativeDecoder.Options(
            maximumTokens: ctx.options.maximumTokens,
            cachedPrefixCount: ctx.reusedPrefix,
            suffixDrafter: suffix,
            grammarConstraint: ctx.constraint as? GrammarConstraint<JSONGrammar>,
            grammarEncoder: { tok.encode($0) },
            maximumDraftLength: 7,
            stopTokens: ctx.options.stopTokens)
        var localState = state
        _ = try decoder.generateGreedy(prompt: ctx.prompt, cache: cache, options: specOptions) { token in
            if Task.isCancelled { return false }
            return Self.consumeToken(
                token, tokenizer: tok, ctx: ctx, cachedCount: ctx.reusedPrefix, state: &localState)
        }
        state = localState
        state.hitBudget = !state.hitStop && state.emittedTokens.count >= ctx.options.maximumTokens
        recordResidentSequence(
            slotIndex: ctx.slotIndex, prompt: ctx.prompt, emitted: state.emittedTokens, cache: cache)
    }

    private func runStandardStream(
        ctx: StreamRunContext,
        cache: any KeyValueCache,
        state: inout StreamState,
        batchEligible: Bool = false,
        cancelled: CancellationFlag = CancellationFlag()
    ) async throws -> Bool {
        let resumeAt = prefillAndPersistSSDBoundaryIfNeeded(
            prompt: ctx.prompt, reusedPrefix: ctx.reusedPrefix, cache: cache)
        // A reused prefix resumes the same stream a fresh prompt runs: the chained decode, and one prefill loop.
        let stream = try model.stream(
            prompt: ctx.prompt, options: ctx.options, cache: cache,
            constraint: ctx.constraint,
            resumingAt: resumeAt, checkpointAt: ctx.checkpointAt)
        var tokens = stream.makeAsyncIterator()
        while let token = try await tokens.next() {
            if Task.isCancelled { break }
            let keepGoing = Self.consumeToken(
                token, tokenizer: tokenizer, ctx: ctx, cachedCount: ctx.reusedPrefix, state: &state)
            report(tokens.lastLogprob, ctx: ctx, state: state)
            if !keepGoing { break }
            if batchEligible, ctx.constraint == nil, liveBatch.joinRequested,
                state.emittedTokens.count < ctx.options.maximumTokens,
                isCacheReconciled(cache, expectedLength: ctx.prompt.count + state.emittedTokens.count)
            {
                await handOffToLiveBatch(ctx: ctx, cache: cache, state: state, cancelled: cancelled)
                return true
            }
        }
        state.hitBudget = !state.hitStop && state.emittedTokens.count >= ctx.options.maximumTokens
        recordResidentSequence(
            slotIndex: ctx.slotIndex, prompt: ctx.prompt, emitted: state.emittedTokens, cache: cache)
        return false
    }

    /// Runs compiled prefill on the uncached prompt suffix followed by compiled single-token decode
    /// while preserving full sampling, penalties, DRY, and grammar constraints.
    private func runPrefixReusingDecode(
        ctx: StreamRunContext,
        cache: any KeyValueCache,
        state: inout StreamState
    ) async throws {
        var tokens = ctx.prompt
        var covered = prefillAndPersistSSDBoundaryIfNeeded(
            prompt: ctx.prompt, reusedPrefix: ctx.reusedPrefix, cache: cache)
        var generator = SeededGenerator(seed: ctx.options.seed)
        var constraint = ctx.constraint
        let arena = ScratchArena()

        while state.emittedTokens.count < ctx.options.maximumTokens {
            await Task.yield()
            if Task.isCancelled { break }
            if let closing = Self.budgetClosure(ctx: ctx, state: state) {
                state.closedByBudget = true
                tokens += closing
                let stopped = closing.contains { token in
                    !Self.consumeToken(
                        token, tokenizer: tokenizer, ctx: ctx, cachedCount: ctx.reusedPrefix, state: &state)
                }
                if stopped || state.emittedTokens.count >= ctx.options.maximumTokens { break }
            }
            if let mark = ctx.checkpointAt, covered < mark, mark < tokens.count {
                _ = try model.logitsOfLastPosition(
                    tokens: Array(tokens[covered ..< mark]), positions: Array(covered ..< mark),
                    cache: cache, scratch: arena)
                covered = mark
                try (cache as? any RecurrentStateRewinding)?.savePrefixCheckpoint()
            }
            let suffix = Array(tokens[covered...])
            let positions = Array(covered ..< tokens.count)
            var logits = try model.logitsOfLastPosition(
                tokens: suffix, positions: positions, cache: cache, scratch: arena)
            covered = tokens.count
            if covered == ctx.checkpointAt {
                try (cache as? any RecurrentStateRewinding)?.savePrefixCheckpoint()
            }
            let raw = ctx.options.logprobs == nil ? [] : logits

            ctx.options.logitBias.apply(to: &logits)
            ctx.options.penalties.apply(to: &logits, history: tokens)
            ctx.options.dry.apply(to: &logits, history: tokens)
            ctx.options.logitBias.enforceBans(on: &logits)
            let gate = Self.constraintGate(state)
            if let active = constraint {
                try Self.mask(
                    &logits, with: active, gate: gate, opening: ctx.reasoningOpenToken,
                    stopTokens: tokenizer.stopTokens)
            }

            let next = ctx.options.policy.token(from: logits, using: &generator)
            let logprob = ctx.options.logprobs.map { TokenLogprob.of(next, in: raw, top: $0) }
            tokens.append(next)
            if gate == .constrained || (gate == .constrainedExceptOpening && next != ctx.reasoningOpenToken) {
                try constraint?.advance(to: next)
            }
            let keepGoing = Self.consumeToken(
                next, tokenizer: tokenizer, ctx: ctx, cachedCount: ctx.reusedPrefix, state: &state)
            report(logprob, ctx: ctx, state: state)
            if !keepGoing || constraint?.isComplete == true { break }
        }
    }

    static func consumeToken(
        _ token: Int,
        tokenizer: GGUFTokenizer,
        ctx: StreamRunContext,
        cachedCount: Int,
        state: inout StreamState
    ) -> Bool {
        if tokenizer.stopTokens.contains(token) {
            state.hitStop = true
            return false
        }
        if state.splitter != nil {
            return consumeReasoningToken(
                token, tokenizer: tokenizer, ctx: ctx, cachedCount: cachedCount, state: &state)
        }
        let (keepGoing, piece) = processEmittedToken(
            token, tokenizer: tokenizer, stopStrings: ctx.request.stopStrings,
            rawAccumulated: &state.rawAccumulated, pendingUTF8: &state.pendingUTF8,
            emittedTokens: &state.emittedTokens)
        if !piece.isEmpty, !ctx.hasTools {
            ctx.continuation.yield(
                StreamEvent(
                    piece: piece, isDone: false, promptTokens: ctx.prompt.count,
                    cachedPromptTokens: cachedCount, completionTokens: state.emittedTokens.count,
                    finishReason: nil, toolCalls: []))
        }
        if !keepGoing {
            state.hitStop = true
            return false
        }
        return true
    }

    private func finishStream(
        ctx: StreamRunContext, cachedCount: Int, state finished: StreamState
    ) {
        var state = finished
        Self.finishReasoning(ctx: ctx, cachedCount: cachedCount, state: &state)
        let answer = state.splitter == nil ? state.rawAccumulated : state.answerText
        var finalRaw = state.rawAccumulated
        if !state.pendingUTF8.isEmpty {
            let tail = String(decoding: state.pendingUTF8, as: UTF8.self)
            finalRaw += tail
            if !ctx.hasTools, !tail.isEmpty {
                ctx.continuation.yield(
                    StreamEvent(
                        piece: tail, isDone: false, promptTokens: ctx.prompt.count,
                        cachedPromptTokens: cachedCount,
                        completionTokens: state.emittedTokens.count,
                        finishReason: nil, toolCalls: []))
            }
        }
        let parsedCalls = ctx.hasTools ? Self.extractToolCalls(from: answer, tools: ctx.request.effectiveTools) : []
        let finalText = ctx.hasTools ? Self.stripToolCallTags(from: answer) : ""
        if ctx.hasTools, !finalText.isEmpty {
            ctx.continuation.yield(
                StreamEvent(
                    piece: finalText, isDone: false, promptTokens: ctx.prompt.count,
                    cachedPromptTokens: cachedCount, completionTokens: state.emittedTokens.count,
                    finishReason: nil, toolCalls: []))
        }
        let finishReason: String =
            if !parsedCalls.isEmpty {
                "tool_calls"
            } else if state.hitBudget {
                "length"
            } else {
                "stop"
            }
        let elapsed = ContinuousClock.now - ctx.startedAt
        let durationSeconds =
            Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18
        recordTelemetry(
            promptTokens: ctx.prompt.count, cachedPromptTokens: cachedCount,
            completionTokens: state.emittedTokens.count, durationSeconds: durationSeconds)
        ctx.continuation.yield(
            StreamEvent(
                piece: "", isDone: true, promptTokens: ctx.prompt.count,
                cachedPromptTokens: cachedCount, completionTokens: state.emittedTokens.count,
                reasoningTokens: state.reasoningTokens, finishReason: finishReason, toolCalls: parsedCalls))
        ctx.continuation.finish()
    }

    /// Sends a generated token's log-probability in an event of its own; the stop token, which the answer never
    /// shows, is not reported.
    private func report(_ logprob: TokenLogprob?, ctx: StreamRunContext, state: StreamState) {
        guard let logprob, !tokenizer.stopTokens.contains(logprob.token) else { return }
        ctx.continuation.yield(
            StreamEvent(
                piece: "", isDone: false, promptTokens: ctx.prompt.count, cachedPromptTokens: ctx.reusedPrefix,
                completionTokens: state.emittedTokens.count, finishReason: nil, toolCalls: [],
                logprobs: [TokenLogprobEntry(logprob, tokenizer: tokenizer)]))
    }
}
