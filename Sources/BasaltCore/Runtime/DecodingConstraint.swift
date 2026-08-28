/// Decides which token identifiers may legally follow what a generation has already emitted, as a mask over the logits. Applied last in the decode loop, after penalties — applying a bonus after the mask could resurrect a forbidden token.
public protocol DecodingConstraint: Sendable {
    /// Not a filter: forbidden entries become `-infinity`, others keep their value. Throws (not all-`-infinity`) when nothing is allowed.
    func mask(_ logits: inout [Float]) throws(EngineError)

    /// Throws if `token` wasn't allowed — the caller sampled from an unmasked row.
    mutating func advance(to token: Int) throws(EngineError)

    var isComplete: Bool { get }

    /// A non-`nil` answer promises `mask` sets exactly these identifiers to `-infinity` (and nothing else), `advance` never changes the set, and `isComplete` never becomes true.
    var invariantlyForbidden: Set<Int>? { get }
}

extension DecodingConstraint {
    public var invariantlyForbidden: Set<Int>? { nil }
}

/// Admits exactly the JSON objects `JSONObjectSchema` describes; value-type state makes evaluating a candidate token a cheap copy-and-discard.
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
        return allowed.sorted()
    }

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
        // Survivors are lifted out, the row flooded with -infinity, then survivors restored — a per-entry membership test would be a set lookup over 128256 entries.
        var kept = [Float](repeating: 0, count: allowed.count)
        for (index, token) in allowed.enumerated() { kept[index] = logits[token] }
        for index in 0..<logits.count { logits[index] = -.infinity }
        for (index, token) in allowed.enumerated() { logits[token] = kept[index] }
    }

    public mutating func advance(to token: Int) throws(EngineError) {
        guard let next = schema.consume(state, alphabet.spelling(of: token)) else {
            throw EngineError.malformedField(
                "token \(token) is not a legal continuation of the constrained object")
        }
        state = next
    }
}
