import BasaltANE
import BasaltCore
import BasaltMetal
import BasaltStructured
import Foundation

extension BasaltEngineSession {
    struct StreamRunContext {
        let slotIndex: Int
        let prompt: [Int]
        let reusedPrefix: Int
        let request: GenerationRequest
        let options: GenerationOptions
        let constraint: GrammarConstraint<JSONGrammar>?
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
        continuation: AsyncThrowingStream<StreamEvent, any Error>.Continuation
    ) async throws {
        guard !isUnloaded else {
            throw EngineError.unsupportedOperation(
                backend: "engine", operation: "Session has been unloaded.")
        }
        let prompt = buildPromptTokens(for: request)
        guard !prompt.isEmpty else {
            continuation.yield(
                StreamEvent(
                    piece: "", isDone: true, promptTokens: 0, cachedPromptTokens: 0,
                    completionTokens: 0, finishReason: "stop", toolCalls: []))
            continuation.finish()
            return
        }

        let constraint = try buildGrammarConstraint(schemaJSON: request.jsonSchema)
        let options = buildGenerationOptions(
            for: request, room: Swift.max(1, contextCapacity - prompt.count))
        let (slotIndex, cache, reusedPrefix) = try await acquireSlotForPrefix(prompt)
        defer { releaseSlot(slotIndex) }
        if prompt.count - reusedPrefix >= 4 {
            await ensureCompiledPrefills(over: cache)
        }
        let ctx = StreamRunContext(
            slotIndex: slotIndex, prompt: prompt, reusedPrefix: reusedPrefix, request: request,
            options: options, constraint: constraint, hasTools: !request.effectiveTools.isEmpty,
            continuation: continuation, reasoningCloseTokens: reasoningCloseTokens,
            reasoningOpenToken: reasoningFormat.flatMap { tokenizer.tokenID(for: $0.openTag) },
            checkpointAt: prefixCheckpointPosition(for: request, prompt: prompt))
        // Skip multi-token suffix verification when the model prunes KV-shared layers on multi-token
        // prefill (Gemma 4): otherwise target.forward falls back to uncompiled host execution.
        let hasKVSharedPruning =
            model.support.kvOwnerLayerCount > 0
            && model.support.kvOwnerLayerCount < model.layerCount
        let canZeroBandwidthSpec =
            request.speculate && request.logprobs == nil
            && isGreedyUnmodified(options)
            && (!hasKVSharedPruning || constraint != nil)
            && (model.architecture.hybrid == nil || (cache is any RecurrentStateRewinding))
            && draftModel == nil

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
        } else if let aneEngine = fullANE, constraint == nil, request.logprobs == nil,
            ctx.prompt.count <= aneEngine.pastCapacity
        {
            reportedCached = 0
            try runFullANEStream(aneEngine: aneEngine, ctx: ctx, cache: cache, state: &state)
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
            try await runStandardStream(ctx: ctx, cache: cache, state: &state)
        }

        finishStream(ctx: ctx, cachedCount: reportedCached, state: state)
    }

    /// Executes **The Killer Combo** (`--ane-hybrid`: full fused ANE prefill -> direct unified-memory
    /// FP16 KV handoff into `MetalKeyValueCache` -> compiled Metal decode) or **Pure ANE** (`--ane`:
    /// fused ANE prefill + fused `S = 1` ANE decode with 0% GPU utilization).
    private func runFullANEStream(
        aneEngine: ANEFullTransformer,
        ctx: StreamRunContext,
        cache: any KeyValueCache,
        state: inout StreamState
    ) throws {
        let pureANE: Bool =
            if case .ane = acceleratorMode { true } else { false }
        let lastHidden = try aneEngine.prefillNormalisedLastState(
            tokens: ctx.prompt, into: pureANE ? nil : cache)
        var logits = try aneEngine.projectLogits(normalisedState: lastHidden, dispatcher: dispatcher)
        var generator = SeededGenerator(seed: ctx.options.seed)
        var position = ctx.prompt.count

        while state.emittedTokens.count < ctx.options.maximumTokens {
            if Task.isCancelled { break }
            let next: Int =
                switch ctx.options.policy {
                    case .greedy: SamplingPolicy.argmax(logits)
                    default:
                        SamplingPolicy.draw(
                            from: ctx.options.policy.distribution(from: logits), using: &generator)
                }
            let keepGoing = Self.consumeToken(
                next, tokenizer: tokenizer, ctx: ctx, cachedCount: 0, state: &state)
            if !keepGoing || ctx.options.stopTokens.contains(next)
                || state.emittedTokens.count >= ctx.options.maximumTokens
            {
                break
            }
            if pureANE {
                let h = try aneEngine.decodeNormalisedState(token: next, position: position)
                logits = try aneEngine.projectLogits(normalisedState: h, dispatcher: dispatcher)
            } else {
                // Compiled Metal Decode takes over directly over the ANE-populated `MetalKeyValueCache`!
                logits = try model.logitsOfLastPosition(
                    tokens: [next], positions: [position], cache: cache)
            }
            position += 1
        }
        state.hitBudget = !state.hitStop && state.emittedTokens.count >= ctx.options.maximumTokens
        if !pureANE {
            recordResidentSequence(
                slotIndex: ctx.slotIndex, prompt: ctx.prompt, emitted: state.emittedTokens, cache: cache)
        }
    }

    private func runMultimodalStream(
        ctx: StreamRunContext,
        cache: any KeyValueCache,
        state: inout StreamState
    ) throws {
        guard let encoder = visionEncoder else {
            throw EngineError.unsupportedOperation(
                backend: "vision",
                operation:
                    "multimodal image inputs require loading a vision projector (--mmproj <mmproj.gguf>)")
        }
        cache.reset()
        var visionEmbeddings: [MutableTensor] = []
        visionEmbeddings.reserveCapacity(ctx.request.imageSources.count)
        for src in ctx.request.imageSources {
            let img = try ImageLoader.load(fromSource: src, for: encoder.configuration)
            visionEmbeddings.append(try encoder.encode(img))
        }
        let segments = buildMultimodalSegments(
            request: ctx.request, fallbackPrompt: ctx.prompt,
            visionEmbeddings: visionEmbeddings, config: encoder.configuration)

        let tok = self.tokenizer
        var localState = state
        _ = try model.generateMultimodal(
            segments: segments, options: ctx.options, cache: cache,
            onToken: { token in
                if Task.isCancelled { return false }
                return Self.consumeToken(
                    token, tokenizer: tok, ctx: ctx, cachedCount: 0, state: &localState)
            },
            onLogprob: { logprob in
                guard !tok.stopTokens.contains(logprob.token) else { return }
                ctx.continuation.yield(
                    StreamEvent(
                        piece: "", isDone: false, promptTokens: ctx.prompt.count, cachedPromptTokens: 0,
                        completionTokens: localState.emittedTokens.count, finishReason: nil, toolCalls: [],
                        logprobs: [TokenLogprobEntry(logprob, tokenizer: tok)]))
            })
        state = localState
        state.hitBudget = !state.hitStop && state.emittedTokens.count >= ctx.options.maximumTokens
        if ctx.slotIndex < slots.count {
            slots[ctx.slotIndex].tokens.removeAll(keepingCapacity: true)
        }
    }

    /// Builds model-appropriate multimodal token + image embedding segments:
    /// - For Idefics3 / SmolVLM (`<fake_token_around_image>` + `<global-img>` present in vocab): wraps
    ///   each image in `<fake_token_around_image><global-img>[vision embeddings]<fake_token_around_image>`
    ///   inside the `<|im_start|>User: ...<end_of_utterance>\nAssistant:` turn.
    /// - Otherwise splices `[vision embeddings]` followed by the prompt tokens.
    private func buildMultimodalSegments(
        request: GenerationRequest,
        fallbackPrompt: [Int],
        visionEmbeddings: [MutableTensor],
        config: VisionConfiguration
    ) -> [MultimodalPromptSegment] {
        let userText =
            request.rawPrompt
            ?? request.messages.last(where: { $0.role == "user" })?.content
            ?? ""
        let fakeTok = tokenizer.tokenID(for: "<fake_token_around_image>")
        let globalImgTok = tokenizer.tokenID(for: "<global-img>")
        let imStartTok = tokenizer.tokenID(for: "<|im_start|>")
        let endUttTok = tokenizer.tokenID(for: "<end_of_utterance>")

        if config.isIdeficsPixelShuffle, let fakeTok, let globalImgTok {
            var segments: [MultimodalPromptSegment] = []
            var prefix: [Int] = []
            if let imStartTok { prefix.append(imStartTok) }
            prefix.append(contentsOf: tokenizer.encode("User:"))
            segments.append(.tokens(prefix))
            for emb in visionEmbeddings {
                segments.append(.tokens([fakeTok, globalImgTok]))
                segments.append(.embeddings(emb))
                segments.append(.tokens([fakeTok]))
            }
            var suffix = tokenizer.encode(userText)
            if let endUttTok { suffix.append(endUttTok) }
            suffix.append(contentsOf: tokenizer.encode("\nAssistant:"))
            segments.append(.tokens(suffix))
            return segments
        }

        var segments = visionEmbeddings.map { MultimodalPromptSegment.embeddings($0) }
        segments.append(.tokens(fallbackPrompt))
        return segments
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
            grammarConstraint: ctx.constraint,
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
        state: inout StreamState
    ) async throws {
        // A reused prefix resumes the same stream a fresh prompt runs: the chained decode, and one prefill loop.
        let stream = try model.stream(
            prompt: ctx.prompt, options: ctx.options, cache: cache,
            constraint: ctx.constraint.map { $0 as any DecodingConstraint },
            resumingAt: ctx.reusedPrefix, checkpointAt: ctx.checkpointAt)
        var tokens = stream.makeAsyncIterator()
        while let token = try await tokens.next() {
            if Task.isCancelled { break }
            let keepGoing = Self.consumeToken(
                token, tokenizer: tokenizer, ctx: ctx, cachedCount: ctx.reusedPrefix, state: &state)
            report(tokens.lastLogprob, ctx: ctx, state: state)
            if !keepGoing { break }
        }
        state.hitBudget = !state.hitStop && state.emittedTokens.count >= ctx.options.maximumTokens
        recordResidentSequence(
            slotIndex: ctx.slotIndex, prompt: ctx.prompt, emitted: state.emittedTokens, cache: cache)
    }

    /// Runs compiled prefill on the uncached prompt suffix followed by compiled single-token decode
    /// while preserving full sampling, penalties, DRY, and grammar constraints.
    private func runPrefixReusingDecode(
        ctx: StreamRunContext,
        cache: any KeyValueCache,
        state: inout StreamState
    ) async throws {
        var tokens = ctx.prompt
        var covered = ctx.reusedPrefix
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

    private static func consumeToken(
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
