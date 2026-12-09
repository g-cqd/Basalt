import BasaltCore
import BasaltStructured
import BasaltText
import Foundation
import FoundationModels

/// Phase-gated constrained decoding for Apple `FoundationModels`: lets a reasoning model think freely inside
/// `<think>...</think>` (streamed into `Transcript.Entry.reasoning`) and engages `JSONGrammar` only once the reasoning
/// block closes, matching `BasaltEngineSession+Reasoning`.
extension RuntimeActor {
    /// How a schema constraint applies to the next token.
    enum ConstraintGate {
        /// Reasoning: the model writes freely.
        case open
        /// The answer, or a model with no reasoning: every token constrained.
        case constrained
        /// Before a block a model may open itself: constrained, except the opening tag stays allowed.
        case constrainedExceptOpening
    }

    /// Whether the model will think on this request.
    var thinks: Bool {
        guard promptFormat.reasoning != nil else { return false }
        return configuration.thinking ?? true
    }

    /// Whether this request needs the phase-gated decode loop (thinking with a schema, or a thinking budget).
    func steersReasoning(schema: GenerationSchema?) -> Bool {
        thinks && (schema != nil || configuration.thinkingBudget != nil)
    }

    /// The tokens appended when `thinkingBudget` runs out: closes the block the way the model closes it.
    var reasoningCloseTokens: [Int] {
        guard let format = promptFormat.reasoning else { return [] }
        return tokenizer.encode("\n" + format.closeTag + "\n\n", mappingAddedTokens: format.tags)
    }

    static func constraintGate(_ phase: ReasoningSplitter.Phase?) -> ConstraintGate {
        switch phase {
            case .reasoning: .open
            case .awaitingOpen: .constrainedExceptOpening
            case .answering, nil: .constrained
        }
    }

    /// Masks `logits` for `gate`, preserving `opening`'s logit when a reasoning block may still open. While reasoning
    /// with an active schema, `stopTokens` are masked out so the model cannot end the turn before closing the block and
    /// emitting valid JSON.
    static func mask(
        _ logits: inout [Float], with constraint: GrammarConstraint<JSONGrammar>, gate: ConstraintGate,
        opening: Int?, stopTokens: Set<Int>
    ) throws {
        switch gate {
            case .open:
                for stop in stopTokens where logits.indices.contains(stop) { logits[stop] = -.infinity }
            case .constrained: try constraint.mask(&logits)
            case .constrainedExceptOpening:
                let kept = opening.flatMap { logits.indices.contains($0) ? logits[$0] : nil }
                try constraint.mask(&logits)
                if let opening, let kept { logits[opening] = kept }
        }
    }

    /// Single-step decode loop that leaves the model unconstrained while reasoning and enforces `ctx.constraint`
    /// once the reasoning block closes (or from token 0 if the model skips opening a block).
    func runReasoningSteeredLoop(
        _ ctx: DecodeContext,
        cache: any KeyValueCache,
        into out: inout DecodeLoopOutput,
        channel: LanguageModelExecutorGenerationChannel
    ) async throws {
        var tokens = ctx.prompt
        var covered = ctx.reusedPrefixCount
        var generator = SeededGenerator(seed: ctx.options.seed)
        var constraint = ctx.constraint
        let arena = ScratchArena()
        let openingToken = promptFormat.reasoning.flatMap { tokenizer.tokenID(for: $0.openTag) }
        let closeTokens = reasoningCloseTokens
        var closedByBudget = false
        var emittedTokens: [Int] = []

        while out.generatedTokens < ctx.options.maximumTokens {
            await Task.yield()
            if Task.isCancelled { break }
            if let budget = configuration.thinkingBudget, !closedByBudget, !closeTokens.isEmpty,
                out.splitter?.phase == .reasoning, out.reasoningTokens >= budget
            {
                closedByBudget = true
                tokens += closeTokens
                for token in closeTokens {
                    emittedTokens.append(token)
                    await appendEmittedToken(token, ctx: ctx, into: &out, channel: channel)
                }
                if out.generatedTokens >= ctx.options.maximumTokens { break }
            }
            var logits: [Float] = []
            while covered < tokens.count {
                if Task.isCancelled { break }
                let end = Swift.min(covered + ctx.options.prefillChunk, tokens.count)
                logits = try model.logitsOfLastPosition(
                    tokens: Array(tokens[covered ..< end]), positions: Array(covered ..< end),
                    cache: cache, scratch: arena)
                covered = end
                if covered < tokens.count { await Task.yield() }
            }
            if Task.isCancelled || logits.isEmpty { break }

            ctx.options.logitBias.apply(to: &logits)
            ctx.options.penalties.apply(to: &logits, history: tokens)
            ctx.options.dry.apply(to: &logits, history: tokens)
            ctx.options.logitBias.enforceBans(on: &logits)

            let gate = Self.constraintGate(out.splitter?.phase)
            if let active = constraint {
                try Self.mask(
                    &logits, with: active, gate: gate, opening: openingToken, stopTokens: tokenizer.stopTokens)
            }

            let next = ctx.options.policy.token(from: logits, using: &generator)
            tokens.append(next)
            if gate == .constrained || (gate == .constrainedExceptOpening && next != openingToken) {
                try constraint?.advance(to: next)
            }
            if tokenizer.stopTokens.contains(next) { break }
            emittedTokens.append(next)
            await appendEmittedToken(next, ctx: ctx, into: &out, channel: channel)
            if constraint?.isComplete == true { break }
        }
        recordResidentSequence(prompt: ctx.prompt, emitted: emittedTokens, cache: cache)
    }

    /// Hybrid prompt reuse: picks the longest match between the live end-of-turn cache state (zero copy) and the
    /// saved prompt-boundary prefix checkpoint, matching `BasaltEngineSession.matchCheckpointedSlot`.
    func prepareHybridPrefix(
        cache: any KeyValueCache, prompt: [Int]
    ) -> (cache: any KeyValueCache, reusedPrefixCount: Int) {
        guard !cachedTokens.isEmpty, prompt.count > 1 else {
            cache.reset()
            cachedTokens.removeAll(keepingCapacity: true)
            return (cache, 0)
        }
        let layers = model.architecture.attentionLayerCount(upTo: model.layerCount)
        let live = cachedTokens.count
        if live < prompt.count, cachedTokens.elementsEqual(prompt[..<live]),
            (try? cache.requirePrefix(live, layers: layers)) != nil
        {
            return (cache, live)
        }
        if let rewinding = cache as? any RecurrentStateRewinding,
            let pos = rewinding.prefixCheckpointPosition, pos > 0, pos < prompt.count, pos <= cachedTokens.count,
            cachedTokens[..<pos].elementsEqual(prompt[..<pos])
        {
            do {
                try rewinding.restorePrefixCheckpoint()
                try cache.requirePrefix(pos, layers: layers)
                cachedTokens = Array(prompt[..<pos])
                return (cache, pos)
            } catch {}
        }
        cache.reset()
        cachedTokens.removeAll(keepingCapacity: true)
        return (cache, 0)
    }

    /// Prefills up to the hybrid prompt-boundary checkpoint (when strictly between `covered` and `prompt.count`) and
    /// saves the prefix checkpoint, so every decode path (speculative, stream, reasoning-steered) shares it.
    func prefillToPrefixCheckpoint(
        prompt: [Int], covered start: Int, chunk: Int, cache: any KeyValueCache
    ) async throws -> Int {
        guard model.architecture.hybrid != nil, prompt.count > 1,
            let rewinding = cache as? any RecurrentStateRewinding,
            let unshared = unsharedChatSuffix(), unshared < prompt.count
        else { return start }
        let mark = prompt.count - Swift.max(1, unshared)
        guard start < mark, mark < prompt.count else { return start }
        let arena = ScratchArena()
        var covered = start
        while covered < mark {
            if Task.isCancelled { return covered }
            let end = Swift.min(covered + Swift.max(1, chunk), mark)
            _ = try model.logitsOfLastPosition(
                tokens: Array(prompt[covered ..< end]), positions: Array(covered ..< end),
                cache: cache, scratch: arena)
            covered = end
            if covered < mark { await Task.yield() }
        }
        try rewinding.savePrefixCheckpoint()
        return covered
    }

    /// Measures how many trailing tokens of a one-turn prompt the next turn does not share (cached per actor).
    private func unsharedChatSuffix() -> Int? {
        if let known = cachedUnsharedSuffix { return known >= 0 ? known : nil }
        let opening: [ChatTurn] = [.init(role: "user", content: "First question?")]
        let longer: [ChatTurn] = [
            .init(role: "user", content: "First question?"), .init(role: "assistant", content: "First answer."),
            .init(role: "user", content: "Second question?")
        ]
        let short = renderProbe(opening)
        let long = renderProbe(longer)
        let shared = zip(short, long).prefix { $0 == $1 }.count
        let unshared = shared > 0 ? short.count - shared : -1
        cachedUnsharedSuffix = unshared
        return unshared >= 0 ? unshared : nil
    }

    private func renderProbe(_ turns: [ChatTurn]) -> [Int] {
        let mode = promptFormat.reasoning != nil ? configuration.thinking : nil
        if let ids = promptFormat.promptTokens(turns: turns, tools: [], thinking: mode) { return ids }
        return tokenizer.formatChat(
            turns.map { $0.framed(reasoning: promptFormat.reasoning) },
            reasoning: promptFormat.reasoning, thinking: mode ?? true)
    }
}
