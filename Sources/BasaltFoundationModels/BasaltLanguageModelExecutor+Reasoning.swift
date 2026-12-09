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

    /// Masks `logits` for `gate`, preserving `opening`'s logit when a reasoning block may still open.
    static func mask(
        _ logits: inout [Float], with constraint: GrammarConstraint<JSONGrammar>, gate: ConstraintGate,
        opening: Int?
    ) throws {
        switch gate {
            case .open: return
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
                try Self.mask(&logits, with: active, gate: gate, opening: openingToken)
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
}
