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
    }

    struct StreamState {
        var rawAccumulated = ""
        var emittedTokens: [Int] = []
        var hitStop = false
        var hitBudget = false
    }

    func executeStream(
        _ request: GenerationRequest,
        continuation: AsyncThrowingStream<StreamEvent, any Error>.Continuation
    ) async throws {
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
        let options = buildGenerationOptions(for: request)
        let (slotIndex, cache, reusedPrefix) = try await acquireSlotForPrefix(prompt)
        defer { releaseSlot(slotIndex) }
        if prompt.count - reusedPrefix >= 4 {
            await ensureCompiledPrefills(over: cache)
        }
        let ctx = StreamRunContext(
            slotIndex: slotIndex, prompt: prompt, reusedPrefix: reusedPrefix, request: request,
            options: options, constraint: constraint, hasTools: !request.tools.isEmpty,
            continuation: continuation)
        // Skip multi-token suffix verification when the model prunes KV-shared layers on multi-token
        // prefill (Gemma 4): otherwise target.forward falls back to uncompiled host execution.
        let hasKVSharedPruning =
            model.support.kvOwnerLayerCount > 0
            && model.support.kvOwnerLayerCount < model.layerCount
        let canZeroBandwidthSpec =
            request.speculate
            && isGreedyUnmodified(options)
            && (!hasKVSharedPruning || constraint != nil)
            && (model.architecture.hybrid == nil || (cache is any RecurrentStateRewinding))
            && draftModel == nil

        var state = StreamState()
        var reportedCached = 0

        if !request.imageSources.isEmpty {
            try runMultimodalStream(ctx: ctx, cache: cache, state: &state)
        } else if let aneEngine = fullANE, constraint == nil,
            ctx.prompt.count <= aneEngine.pastCapacity
        {
            reportedCached = 0
            try runFullANEStream(aneEngine: aneEngine, ctx: ctx, cache: cache, state: &state)
        } else if var drafter = dflashDrafter, request.speculate, constraint == nil,
            isGreedyUnmodified(options),
            model.architecture.hybrid == nil || (cache is any RecurrentStateRewinding)
        {
            reportedCached = reusedPrefix
            try await runDFlashSpeculation(
                drafter: &drafter, ctx: ctx, cache: cache, state: &state)
        } else if let draft = draftModel, request.speculate, constraint == nil,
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
            segments: segments, options: ctx.options, cache: cache
        ) { token in
            if Task.isCancelled { return false }
            return Self.consumeToken(
                token, tokenizer: tok, ctx: ctx, cachedCount: 0, state: &localState)
        }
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
        if ctx.reusedPrefix == 0 {
            let stream = try model.stream(
                prompt: ctx.prompt, options: ctx.options, cache: cache,
                constraint: ctx.constraint.map { $0 as any DecodingConstraint })
            for try await token in stream {
                if Task.isCancelled { break }
                if !Self.consumeToken(
                    token, tokenizer: tokenizer, ctx: ctx, cachedCount: 0, state: &state)
                {
                    break
                }
            }
        } else {
            try await runPrefixReusingDecode(ctx: ctx, cache: cache, state: &state)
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
            let suffix = Array(tokens[covered...])
            let positions = Array(covered ..< tokens.count)
            var logits = try model.logitsOfLastPosition(
                tokens: suffix, positions: positions, cache: cache, scratch: arena)
            covered = tokens.count

            ctx.options.logitBias.apply(to: &logits)
            ctx.options.penalties.apply(to: &logits, history: tokens)
            ctx.options.dry.apply(to: &logits, history: tokens)
            ctx.options.logitBias.enforceBans(on: &logits)
            if let active = constraint { try active.mask(&logits) }

            let next = ctx.options.policy.token(from: logits, using: &generator)
            tokens.append(next)
            try constraint?.advance(to: next)
            if !Self.consumeToken(
                next, tokenizer: tokenizer, ctx: ctx, cachedCount: ctx.reusedPrefix, state: &state)
                || constraint?.isComplete == true
            {
                break
            }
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
        let (keepGoing, piece) = processEmittedToken(
            token, tokenizer: tokenizer, stopStrings: ctx.request.stopStrings,
            rawAccumulated: &state.rawAccumulated, emittedTokens: &state.emittedTokens)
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
        ctx: StreamRunContext, cachedCount: Int, state: StreamState
    ) {
        let parsedCalls = ctx.hasTools ? Self.extractToolCalls(from: state.rawAccumulated) : []
        let finalText = ctx.hasTools ? Self.stripToolCallTags(from: state.rawAccumulated) : ""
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
        ctx.continuation.yield(
            StreamEvent(
                piece: "", isDone: true, promptTokens: ctx.prompt.count,
                cachedPromptTokens: cachedCount, completionTokens: state.emittedTokens.count,
                finishReason: finishReason, toolCalls: parsedCalls))
        ctx.continuation.finish()
    }

    // MARK: - Tool Calling Codec

    static func renderToolPrompt(_ tools: [ToolDefinitionWire]) -> String {
        var lines: [String] = [
            "You have access to the following tools. To call a tool, emit:",
            "<tool_call>{\"name\":\"<tool_name>\",\"arguments\":{...}}</tool_call>",
            "Available tools:"
        ]
        for tool in tools {
            let fn = tool.function
            let desc = fn.description ?? ""
            let params = fn.parameters?.jsonString() ?? "{}"
            lines.append("- \(fn.name): \(desc) parameters=\(params)")
        }
        return lines.joined(separator: "\n")
    }

    static func extractToolCalls(from text: String) -> [ToolCallWire] {
        var calls: [ToolCallWire] = []
        var cursor = text.startIndex
        let openTag = "<tool_call>"
        let closeTag = "</tool_call>"
        var index = 0
        while let openRange = text.range(of: openTag, range: cursor ..< text.endIndex),
            let closeRange = text.range(of: closeTag, range: openRange.upperBound ..< text.endIndex)
        {
            let body = text[openRange.upperBound ..< closeRange.lowerBound]
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if let data = body.data(using: .utf8),
                let parsed = try? JSONDecoder().decode(ParsedToolInvocation.self, from: data)
            {
                let argsJSON = parsed.arguments?.jsonString() ?? "{}"
                calls.append(
                    ToolCallWire(
                        id: "call_\(index)_\(UUID().uuidString.prefix(8))",
                        type: "function",
                        function: ToolFunctionWire(name: parsed.name, arguments: argsJSON)))
                index += 1
            }
            cursor = closeRange.upperBound
        }
        return calls
    }

    static func stripToolCallTags(from text: String) -> String {
        var result = text
        let openTag = "<tool_call>"
        let closeTag = "</tool_call>"
        while let openRange = result.range(of: openTag),
            let closeRange = result.range(of: closeTag, range: openRange.upperBound ..< result.endIndex)
        {
            result.removeSubrange(openRange.lowerBound ..< closeRange.upperBound)
        }
        return result.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private struct ParsedToolInvocation: Decodable {
        let name: String
        let arguments: RawJSONValue?
    }

    static func processEmittedToken(
        _ token: Int,
        tokenizer: GGUFTokenizer,
        stopStrings: [String],
        rawAccumulated: inout String,
        emittedTokens: inout [Int]
    ) -> (keepGoing: Bool, piece: String) {
        let piece = tokenizer.decode([token], skipSpecial: true)
        emittedTokens.append(token)
        guard !piece.isEmpty else { return (true, "") }
        let previousLen = rawAccumulated.count
        rawAccumulated += piece
        for stop in stopStrings where !stop.isEmpty {
            if let range = rawAccumulated.range(of: stop) {
                let prefix = String(rawAccumulated[..<range.lowerBound])
                let delta = prefix.count > previousLen ? String(prefix.dropFirst(previousLen)) : ""
                rawAccumulated = prefix
                return (false, delta)
            }
        }
        return (true, piece)
    }

    func buildGenerationOptions(for request: GenerationRequest) -> GenerationOptions {
        let policy: SamplingPolicy =
            request.temperature <= 0
            ? .greedy
            : .configured(
                SamplingConfiguration(
                    temperature: request.temperature, topK: request.topK, topP: request.topP,
                    minP: request.minP, typicalP: request.typicalP, topNSigma: request.topNSigma))
        let penalties = RepetitionPenalties(
            repetition: request.repetitionPenalty,
            frequency: request.frequencyPenalty,
            presence: request.presencePenalty)
        let dry =
            request.dryMultiplier > 0
            ? DRYPenalty(
                multiplier: request.dryMultiplier, base: request.dryBase,
                allowedLength: request.dryAllowedLength)
            : .none
        let bias = request.logitBias.isEmpty ? LogitBias.none : LogitBias(request.logitBias)
        return GenerationOptions(
            maximumTokens: request.maxTokens, policy: policy, penalties: penalties,
            seed: request.seed, stopTokens: tokenizer.stopTokens, logitBias: bias, dry: dry)
    }

    func isGreedyUnmodified(_ options: GenerationOptions) -> Bool {
        guard case .greedy = options.policy else { return false }
        return !options.penalties.isActive && !options.logitBias.isActive && !options.dry.isActive
    }
}
