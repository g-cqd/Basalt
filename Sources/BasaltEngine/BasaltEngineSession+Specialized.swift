import BasaltCore
import Foundation

#if ANE
    import BasaltANE
#endif

extension BasaltEngineSession {
    var hasFullANE: Bool {
        #if ANE
            return fullANE != nil
        #else
            return false
        #endif
    }

    func maybeRunFullANE(
        ctx: StreamRunContext,
        request: GenerationRequest,
        constraint: (any DecodingConstraint)?,
        cache: any KeyValueCache,
        state: inout StreamState
    ) throws -> Int? {
        #if ANE
            guard let aneEngine = fullANE, constraint == nil, request.logprobs == nil,
                ctx.prompt.count <= aneEngine.pastCapacity
            else { return nil }
            try runFullANEStream(aneEngine: aneEngine, ctx: ctx, cache: cache, state: &state)
            return 0
        #else
            return nil
        #endif
    }

    #if ANE
        /// Executes **The Killer Combo** (`--ane-hybrid`: full fused ANE prefill -> direct unified-memory
        /// FP16 KV handoff into `MetalKeyValueCache` -> compiled Metal decode) or **Pure ANE** (`--ane`:
        /// fused ANE prefill + fused `S = 1` ANE decode with 0% GPU utilization).
        func runFullANEStream(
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
    #endif

    func runMultimodalStream(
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
}
