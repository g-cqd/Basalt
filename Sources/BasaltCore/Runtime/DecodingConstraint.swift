/// Decides which token identifiers may legally follow what a generation has
/// already emitted, as a mask over the logits.
///
/// **A mask, not a filter.** The constraint sets the forbidden entries to
/// negative infinity and leaves the rest exactly as the model produced them, so
/// everything downstream — temperature, top-p, penalties, the speculative
/// acceptance ratio — keeps working on a distribution that is still the model's,
/// merely supported on fewer tokens. A constraint that instead *chose* a token
/// would be a second sampler, and the two would disagree about seeds.
///
/// **Why it is a protocol.** The schema this application needs is one source of
/// a constraint. A compiled grammar, a regular expression, a "must be one of
/// these strings" list and a tool-call signature are others, and all of them
/// answer the same two questions — which tokens now, and what changes when one
/// is taken. Naming those two questions is the whole abstraction; the JSON shape
/// is an implementation of it and not a special case in the decode loop.
///
/// ### Order of application
/// The decode loop applies penalties first and the constraint last. A masked
/// token must stay masked: a repetition penalty applied *after* the mask would
/// leave `-infinity` alone, but a *bonus* applied after it could resurrect a
/// token the grammar forbids, and a grammar that can be overridden is not one.
public protocol DecodingConstraint: Sendable {
    /// Forbids every token the constraint does not currently allow.
    ///
    /// - Parameter logits: one score per vocabulary entry, modified in place.
    ///   Allowed entries keep their value; the rest become `-infinity`.
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` when the row is
    ///   not the vocabulary the constraint was built for, or
    ///   ``EngineError/malformedField(_:)`` when nothing at all is allowed —
    ///   which is a dead end the caller must hear about rather than a row of
    ///   negative infinities to sample from.
    /// - Complexity: implementation-defined, but expected to be far below
    ///   O(*vocabulary* · *token length*): a decode step has microseconds, not
    ///   milliseconds, to spare.
    func mask(_ logits: inout [Float]) throws(EngineError)

    /// Moves the constraint past a token that has been emitted.
    ///
    /// - Throws: ``EngineError/malformedField(_:)`` when the token was not one
    ///   the constraint allowed, which means the caller sampled from an
    ///   unmasked row.
    mutating func advance(to token: Int) throws(EngineError)

    /// Whether what has been emitted is a complete, legal document.
    ///
    /// The signal a generation loop stops on. It is not the same as "no token is
    /// allowed": a grammar may be satisfiable and extendable at once, and
    /// stopping at the first satisfied state is what makes a constrained run
    /// emit exactly one object rather than one object and whatever came next.
    var isComplete: Bool { get }

    /// The identifiers this constraint forbids **for the whole generation**, or
    /// `nil` when what it allows depends on what has been emitted.
    ///
    /// **What answering this promises.** A non-`nil` answer says the constraint
    /// is exactly "these identifiers, never" — that ``mask(_:)`` sets precisely
    /// these to `-infinity` and touches nothing else, that ``advance(to:)``
    /// changes nothing, and that ``isComplete`` never becomes true. A grammar
    /// cannot say that and must not try.
    ///
    /// **Why the decode loop needs it stated rather than inferred.** A batch of
    /// decode steps is chosen on the device, several steps ahead of anything the
    /// host has seen, so a mask that depends on the tokens in that batch cannot
    /// be computed before it runs. A constraint that *is* a fixed set can be
    /// handed to the device once and skipped in the reduction, which is what the
    /// `-infinity` mask amounts to; a constraint that is not falls back to one
    /// step per submission and behaves exactly as it always did.
    var invariantlyForbidden: Set<Int>? { get }
}

extension DecodingConstraint {
    /// `nil`: a constraint says nothing about invariance unless it says so.
    ///
    /// The safe default, and deliberately the one that costs speed rather than
    /// correctness — a constraint wrongly claiming invariance would mask the
    /// wrong tokens several steps deep into a batch, which produces fluent
    /// output that no longer satisfies the grammar.
    public var invariantlyForbidden: Set<Int>? { nil }
}

/// A ``DecodingConstraint`` that admits exactly the JSON objects a
/// ``JSONObjectSchema`` describes.
///
/// The state is a value, so deciding whether a token is legal is running a copy
/// of the automaton forward over that token's spelling and discarding it. No
/// undo, no backtracking, no shared mutable position — which is what lets the
/// mask be computed for tens of thousands of candidate tokens without the
/// constraint ever being in an inconsistent state.
public struct SchemaConstraint: DecodingConstraint {
    private let schema: JSONObjectSchema
    private let alphabet: TokenAlphabet
    private var state: JSONObjectSchema.State

    public init(schema: JSONObjectSchema, alphabet: TokenAlphabet) {
        self.schema = schema
        self.alphabet = alphabet
        self.state = schema.initialState
    }

    public var isComplete: Bool { state.isComplete }

    /// The identifiers the automaton would accept right now, ascending.
    ///
    /// Computed in two stages, and the first is what makes it affordable. The
    /// automaton is asked which of the 256 *bytes* it would accept — 256 cheap
    /// transitions — and only the tokens beginning with one of those are then
    /// run through in full. A JSON object admits between one and about fourteen
    /// distinct first bytes at any point, so this tests a few hundred tokens
    /// rather than the whole vocabulary.
    ///
    /// - Complexity: O(256 + *candidates* · *token length*), where *candidates*
    ///   is the number of tokens starting with an accepted byte. Independent of
    ///   the vocabulary except through that.
    public func allowedTokens() -> [Int] {
        guard !state.isComplete else { return [] }
        var allowed: [Int] = []
        for value in 0...255 {
            let byte = UInt8(value)
            guard schema.step(state, byte) != nil else { continue }
            for token in alphabet.tokens(startingWith: byte) {
                if schema.consume(state, alphabet.spelling(of: token)) != nil {
                    allowed.append(token)
                }
            }
        }
        // The buckets are ascending within themselves but were visited in byte
        // order, so the union is not. Sorted because a caller comparing two
        // runs' allowed sets should not have to care which byte a token started
        // with.
        return allowed.sorted()
    }

    /// - Complexity: O(*vocabulary*) for the mask itself, on top of
    ///   ``allowedTokens()``.
    public func mask(_ logits: inout [Float]) throws(EngineError) {
        guard logits.count == alphabet.vocabularySize else {
            throw EngineError.shapeMismatch(
                expected: [alphabet.vocabularySize], actual: [logits.count])
        }
        let allowed = allowedTokens()
        guard !allowed.isEmpty else {
            throw EngineError.malformedField(
                "the schema constraint admits no token here: no spelling in the alphabet "
                    + "continues the object. A vocabulary missing the characters the schema "
                    + "needs — most often the quote or the brace — is the usual cause")
        }
        // The surviving values are lifted out before the row is flattened, which
        // is one pass over the vocabulary and two over the survivors. Masking in
        // place by testing membership would be a set lookup per entry, and at
        // 128256 entries per token that is the more expensive arrangement.
        var kept = [Float](repeating: 0, count: allowed.count)
        for (index, token) in allowed.enumerated() { kept[index] = logits[token] }
        for index in 0..<logits.count { logits[index] = -.infinity }
        for (index, token) in allowed.enumerated() { logits[token] = kept[index] }
    }

    /// - Complexity: O(*token length*).
    public mutating func advance(to token: Int) throws(EngineError) {
        guard let next = schema.consume(state, alphabet.spelling(of: token)) else {
            throw EngineError.malformedField(
                "token \(token) is not a legal continuation of the constrained object")
        }
        state = next
    }
}
