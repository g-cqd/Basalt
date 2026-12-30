import BasaltCore
import BasaltMetal
import BasaltStructured
import Foundation

extension BasaltEngineSession {
    struct HybridMTPBundle {
        let head: HybridDraftHead
        let compiledHead: CompiledDraftHead
        let verifier: CompiledHybridVerify
        let headCache: any KeyValueCache
    }

    func maybeRunSpeculativeStream(
        ctx: StreamRunContext,
        cache: any KeyValueCache,
        state: inout StreamState
    ) async throws -> Int? {
        let request = ctx.request
        let options = ctx.options
        let constraint = ctx.constraint
        if let dflash2 = dflash2Model, request.speculate, request.logprobs == nil, constraint == nil,
            !options.penalties.isActive, !options.logitBias.isActive, !options.dry.isActive,
            model.architecture.hybrid == nil
        {
            return try await runDFlash2Speculation(
                dflash2: dflash2, ctx: ctx, cache: cache, state: &state)
        }
        if var drafter = dflashDrafter, request.speculate, request.logprobs == nil, constraint == nil,
            isGreedyUnmodified(options),
            model.architecture.hybrid == nil || (cache is any RecurrentStateRewinding)
        {
            try await runDFlashSpeculation(drafter: &drafter, ctx: ctx, cache: cache, state: &state)
            return ctx.reusedPrefix
        }
        if let draft = draftModel, request.speculate, request.logprobs == nil, constraint == nil,
            model.architecture.hybrid == nil, !options.penalties.isActive,
            !options.logitBias.isActive, !options.dry.isActive
        {
            try await runCrossModelSpeculation(draft: draft, ctx: ctx, cache: cache, state: &state)
            return 0
        }
        if try await maybeRunHybridMTPSpec(ctx: ctx, cache: cache, state: &state) {
            return ctx.reusedPrefix
        }
        if canUseZeroBandwidthSpec(
            request: request, options: options, constraint: constraint, cache: cache)
        {
            try await runZeroBandwidthSpeculation(ctx: ctx, cache: cache, state: &state)
            return ctx.reusedPrefix
        }
        return nil
    }

    func canUseHybridMTPSpec(
        request: GenerationRequest,
        options: GenerationOptions,
        constraint: (any DecodingConstraint)?,
        cache: any KeyValueCache
    ) -> Bool {
        guard request.speculate, request.logprobs == nil, !liveBatch.joinRequested,
            constraint == nil, isGreedyUnmodified(options), draftModel == nil,
            model.architecture.hybrid != nil, cache is any RecurrentStateRewinding,
            metal != nil
        else { return false }
        return HybridDraftHead.isSupported(by: model)
    }

    /// Lazily compiles the model's native multi-token-prediction draft head (`blk.N.nextn.*`) and
    /// two-position shared-weight Metal verify region on the first eligible greedy request.
    func ensureHybridMTP(over cache: any KeyValueCache) async -> HybridMTPBundle? {
        if !preparedHybridMTP {
            preparedHybridMTP = true
            guard let metal, let head = try? HybridDraftHead(of: model) else { return nil }
            let headCap = Swift.max(contextCapacity, 2048)
            guard let headShape = try? head.compiledCacheShape(of: model, capacity: headCap),
                let headCache = try? MetalKeyValueCache(shape: headShape, on: metal)
            else { return nil }
            let lm = model
            let builtHead = await head.compiled(for: lm, over: headCache)
            let builtVerify = await MetalBackend.withTwoPositionVerifyKnobs {
                await CompiledHybridVerify.compiled(for: lm, over: cache)
            }
            guard !isUnloaded, let compiledHead = builtHead.head, let verifier = builtVerify.verify
            else { return nil }
            hybridMTPHead = head
            compiledMTPHead = compiledHead
            compiledMTPVerify = verifier
            reusableMTPHeadCache = headCache
        }
        guard let head = hybridMTPHead, let compiledHead = compiledMTPHead,
            let verifier = compiledMTPVerify, let headCache = reusableMTPHeadCache,
            verifier.accepts(cache), compiledHead.accepts(headCache)
        else { return nil }
        return HybridMTPBundle(
            head: head, compiledHead: compiledHead, verifier: verifier, headCache: headCache)
    }

    func maybeRunHybridMTPSpec(
        ctx: StreamRunContext,
        cache: any KeyValueCache,
        state: inout StreamState
    ) async throws -> Bool {
        guard
            canUseHybridMTPSpec(
                request: ctx.request, options: ctx.options, constraint: ctx.constraint, cache: cache),
            let rewinding = cache as? any RecurrentStateRewinding,
            let mtp = await ensureHybridMTP(over: cache)
        else { return false }
        let resumeAt = prefillAndPersistSSDBoundaryIfNeeded(
            prompt: ctx.prompt, reusedPrefix: ctx.reusedPrefix, cache: cache)
        mtp.headCache.reset()
        let spec = HybridSpeculativeDecoding(
            model: model, head: mtp.head, compiledHead: mtp.compiledHead, verifier: mtp.verifier)
        let tok = self.tokenizer
        var localState = state
        _ = try spec.generate(
            prompt: ctx.prompt, maximumTokens: ctx.options.maximumTokens,
            stopTokens: ctx.options.stopTokens, cache: rewinding, headCache: mtp.headCache,
            cachedPrefixCount: resumeAt
        ) { token in
            if Task.isCancelled { return false }
            return Self.consumeToken(
                token, tokenizer: tok, ctx: ctx, cachedCount: ctx.reusedPrefix, state: &localState)
        }
        state = localState
        state.hitBudget = !state.hitStop && state.emittedTokens.count >= ctx.options.maximumTokens
        recordResidentSequence(
            slotIndex: ctx.slotIndex, prompt: ctx.prompt, emitted: state.emittedTokens, cache: cache)
        return true
    }
}
