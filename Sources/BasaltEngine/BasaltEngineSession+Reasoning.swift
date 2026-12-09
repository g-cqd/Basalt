import BasaltCore
import BasaltStructured
import Foundation

/// Reasoning models: what a request's thinking settings change, and how their output is separated.
///
/// Every decode path emits through `consumeToken`, so splitting needs nothing from them. Two settings
/// need the host-driven loop, because they act between tokens: a thinking budget, which closes the block
/// for the model once it has spent its tokens, and a JSON schema, which must constrain the answer and not
/// the reasoning before it.
extension BasaltEngineSession {
    /// Default completion length when the client gives none and the model thinks: reasoning alone
    /// routinely runs to thousands of tokens, so a chat default of a few hundred ends mid-thought.
    public static let thinkingMaxTokens = 8192

    /// Default temperature when the client gives none and the model thinks. Every reasoning family here
    /// recommends 0.6 and warns that greedy decoding loops while thinking.
    public static let thinkingTemperature: Float = 0.6

    /// Whether `mode` makes this model think. A model with no ``ReasoningFormat`` never does.
    public nonisolated func thinks(_ mode: ThinkingMode) -> Bool {
        reasoningFormat != nil && mode != .disabled
    }

    /// `fallback`, or ``thinkingMaxTokens`` when `mode` makes this model think.
    public nonisolated func defaultMaxTokens(thinking mode: ThinkingMode, fallback: Int) -> Int {
        thinks(mode) ? Swift.max(fallback, Self.thinkingMaxTokens) : fallback
    }

    /// `fallback`, or ``thinkingTemperature`` when `mode` makes this model think.
    public nonisolated func defaultTemperature(thinking mode: ThinkingMode, fallback: Float) -> Float {
        thinks(mode) ? Self.thinkingTemperature : fallback
    }

    /// The splitter a request's output runs through, or `nil` for a model that does not reason — and for a raw
    /// prompt that set no thinking, whose output is returned as raw as its prompt went in.
    func reasoningSplitter(for request: GenerationRequest) -> ReasoningSplitter? {
        guard let format = reasoningFormat else { return nil }
        let inside: Bool
        if request.rawPrompt != nil {
            guard setsThinking(request) else { return nil }
            inside = format.opensInPrompt && thinks(request.thinking)
        } else if request.continueFinalMessage, let last = request.messages.last {
            // A continued message is inside the block when its last tag opened one.
            let open = last.content.range(of: format.openTag, options: .backwards)
            let close = last.content.range(of: format.closeTag, options: .backwards)
            inside = open.map { open in close.map { $0.lowerBound < open.lowerBound } ?? true } ?? false
        } else {
            inside = format.opensInPrompt && thinks(request.thinking)
        }
        return ReasoningSplitter(format: format, startsInsideReasoning: inside)
    }

    /// A finished completion's answer, reasoning and reasoning-token count, decoded as the stream decodes.
    func separate(_ tokens: [Int], for request: GenerationRequest) -> (
        text: String, reasoning: String, reasoningTokens: Int
    ) {
        guard var splitter = reasoningSplitter(for: request) else {
            return (tokenizer.decode(tokens, skipSpecial: true), "", 0)
        }
        var raw = ""
        var pending: [UInt8] = []
        var emitted: [Int] = []
        var delta = ReasoningSplitter.Delta()
        var count = 0
        for token in tokens {
            let before = splitter.phase
            let (_, piece) = Self.processEmittedToken(
                token, tokenizer: tokenizer, stopStrings: [], rawAccumulated: &raw, pendingUTF8: &pending,
                emittedTokens: &emitted)
            let step = piece.isEmpty ? ReasoningSplitter.Delta() : splitter.feed(piece)
            if before == .reasoning || splitter.phase == .reasoning { count += 1 }
            delta.reasoning += step.reasoning
            delta.content += step.content
        }
        let tail = pending.isEmpty ? .init() : splitter.feed(String(decoding: pending, as: UTF8.self))
        let rest = splitter.finish()
        return (
            delta.content + tail.content + rest.content, delta.reasoning + tail.reasoning + rest.reasoning,
            count
        )
    }

    /// Whether the request must take the host-driven loop: it thinks, and a budget or a schema must act
    /// between its tokens.
    func steersReasoning(_ request: GenerationRequest, constraint: GrammarConstraint<JSONGrammar>?) -> Bool {
        thinks(request.thinking) && (request.thinkingBudget != nil || constraint != nil)
    }

    /// A past assistant turn as a client sends it back, answer and reasoning apart, joined in the tags the
    /// prompt builder renders as the model's template does. `answer` unchanged for a model that does not
    /// reason or a turn with no reasoning.
    public nonisolated func historyTurn(answer: String, reasoning: String?) -> String {
        guard let reasoning, !reasoning.isEmpty, let format = reasoningFormat else { return answer }
        return format.openTag + "\n" + reasoning + "\n" + format.closeTag + "\n\n" + answer
    }

    /// A request's thinking settings, as the server reports them in logs and the CLI in its header.
    public nonisolated func describeThinking(_ request: GenerationRequest) -> String {
        guard reasoningFormat != nil else { return "model does not reason" }
        guard thinks(request.thinking) else { return "thinking off" }
        return request.thinkingBudget.map { "thinking, budget \($0) tokens" } ?? "thinking"
    }

    /// What the loop appends when the budget is spent: the block closed as the model closes it.
    var reasoningCloseTokens: [Int] {
        guard let format = reasoningFormat else { return [] }
        return tokenizer.encode("\n" + format.closeTag + "\n\n", mappingAddedTokens: format.tags)
    }

    /// The tokens to append now, if the request's thinking budget has just run out.
    static func budgetClosure(ctx: StreamRunContext, state: StreamState) -> [Int]? {
        guard let budget = ctx.request.thinkingBudget, !state.closedByBudget,
            state.splitter?.phase == .reasoning, state.reasoningTokens >= budget
        else { return nil }
        return ctx.reasoningCloseTokens
    }

    /// How a schema constraint applies to the next token.
    enum ConstraintGate {
        /// Reasoning: the model writes freely.
        case open
        /// The answer, or a model with no reasoning: every token constrained.
        case constrained
        /// Before a block a model may open itself: constrained, but the opening tag stays allowed.
        case constrainedExceptOpening
    }

    static func constraintGate(_ state: StreamState) -> ConstraintGate {
        switch state.splitter?.phase {
            case .reasoning: .open
            case .awaitingOpen: .constrainedExceptOpening
            case .answering, nil: .constrained
        }
    }

    /// Masks `logits` for `gate`, keeping `opening`'s logit where a block may still open.
    static func mask(
        _ logits: inout [Float], with constraint: GrammarConstraint<JSONGrammar>, gate: ConstraintGate,
        opening: Int?, stopTokens: Set<Int> = []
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

    /// `consumeToken` for a model that reasons: the decoded text goes through the splitter, stop strings
    /// match the answer only, and reasoning streams even while tool calls hold the answer back.
    static func consumeReasoningToken(
        _ token: Int, tokenizer: GGUFTokenizer, ctx: StreamRunContext, cachedCount: Int,
        state: inout StreamState
    ) -> Bool {
        guard var splitter = state.splitter else { return true }
        let before = splitter.phase
        let (_, piece) = processEmittedToken(
            token, tokenizer: tokenizer, stopStrings: [], rawAccumulated: &state.rawAccumulated,
            pendingUTF8: &state.pendingUTF8, emittedTokens: &state.emittedTokens)
        let delta = piece.isEmpty ? ReasoningSplitter.Delta() : splitter.feed(piece)
        if before == .reasoning || splitter.phase == .reasoning { state.reasoningTokens += 1 }
        state.splitter = splitter
        let keepGoing = release(delta, ctx: ctx, cachedCount: cachedCount, state: &state)
        if !keepGoing { state.hitStop = true }
        return keepGoing
    }

    /// Flushes what the splitter and the UTF-8 decoder still hold, at the end of the output.
    static func finishReasoning(ctx: StreamRunContext, cachedCount: Int, state: inout StreamState) {
        guard var splitter = state.splitter else { return }
        var delta = ReasoningSplitter.Delta()
        if !state.pendingUTF8.isEmpty {
            let tail = String(decoding: state.pendingUTF8, as: UTF8.self)
            state.pendingUTF8 = []
            state.rawAccumulated += tail
            delta = splitter.feed(tail)
        }
        let rest = splitter.finish()
        delta.reasoning += rest.reasoning
        delta.content += rest.content
        state.splitter = splitter
        _ = release(delta, ctx: ctx, cachedCount: cachedCount, state: &state)
    }

    /// Appends `delta`'s answer to the answer so far, cut at the first stop string, and yields what is
    /// new. Whether generation may go on.
    private static func release(
        _ delta: ReasoningSplitter.Delta, ctx: StreamRunContext, cachedCount: Int,
        state: inout StreamState
    ) -> Bool {
        var answer = delta.content
        var keepGoing = true
        if !answer.isEmpty {
            let previous = state.answerText.count
            state.answerText += answer
            for stop in ctx.request.stopStrings where !stop.isEmpty {
                guard let range = state.answerText.range(of: stop) else { continue }
                let prefix = String(state.answerText[..<range.lowerBound])
                answer = prefix.count > previous ? String(prefix.dropFirst(previous)) : ""
                state.answerText = prefix
                keepGoing = false
                break
            }
        }
        let piece = ctx.hasTools ? "" : answer
        if !piece.isEmpty || !delta.reasoning.isEmpty {
            ctx.continuation.yield(
                StreamEvent(
                    piece: piece, reasoning: delta.reasoning, isDone: false, promptTokens: ctx.prompt.count,
                    cachedPromptTokens: cachedCount, completionTokens: state.emittedTokens.count,
                    reasoningTokens: state.reasoningTokens, finishReason: nil, toolCalls: []))
        }
        return keepGoing
    }
}
