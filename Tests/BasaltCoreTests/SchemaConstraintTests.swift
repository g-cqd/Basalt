import Foundation
import Testing

@testable import BasaltCore

/// A constrained sampler's guarantee is not "usually valid JSON". It is that an
/// invalid document is *unreachable* — there is no sequence of draws, at any
/// temperature and any seed, that produces one. So these tests are about the
/// shape of the reachable set, not about a sample from it.
@Suite("Schema constraint")
struct SchemaConstraintTests {
    /// A vocabulary of short pieces, deliberately including ones that straddle
    /// a decision point — `":` and `12,` and `"}` — because a per-token
    /// constraint that could not split those would have to forbid them, and a
    /// real vocabulary is mostly made of them.
    private static let pieces = [
        "{", "}", "\"", ":", ",", " ", "\n", "a", "b", "ab", "score", "sc", "ore",
        "0", "1", "2", "5", "9", "12", "20", "21", "99", "-",
        "\":", "\"a", "a\"", "12,", "\"}", "{\"", "hello", "true", "null", "["
    ]

    private func alphabet(extra: [String] = []) throws -> TokenAlphabet {
        let all = Self.pieces + extra
        var spellings: [Int: String] = [:]
        for (index, piece) in all.enumerated() { spellings[index] = piece }
        // One identifier past the end with no spelling at all: a control token,
        // which must never be reachable through a constraint.
        return try TokenAlphabet(strings: spellings, vocabularySize: all.count + 1)
    }

    private func text(_ tokens: [Int], _ alphabet: TokenAlphabet) -> String {
        String(decoding: tokens.flatMap { alphabet.spelling(of: $0) }, as: UTF8.self)
    }

    /// Drives the constraint greedily by always taking the lowest allowed
    /// identifier, which is deterministic and explores the shortest document.
    private func run(
        _ schema: JSONObjectSchema, _ alphabet: TokenAlphabet, choosing pick: ([Int]) -> Int
    ) throws -> [Int] {
        var constraint = SchemaConstraint(schema: schema, alphabet: alphabet)
        var emitted: [Int] = []
        while !constraint.isComplete {
            let allowed = constraint.allowedTokens()
            #expect(!allowed.isEmpty, "dead end after \(text(emitted, alphabet))")
            guard !allowed.isEmpty else { break }
            let token = pick(allowed)
            emitted.append(token)
            try constraint.advance(to: token)
            #expect(emitted.count < 200, "the constraint is not converging")
            guard emitted.count < 200 else { break }
        }
        return emitted
    }

    @Test func `the shortest document the constraint allows is the object asked for`() throws {
        let alphabet = try alphabet()
        let schema = try JSONObjectSchema(
            integerProperties: ["a", "b"], bounds: 1 ... 20, whitespaceRun: 0)
        let emitted = try run(schema, alphabet) { $0[0] }
        #expect(text(emitted, alphabet) == "{\"a\":1,\"b\":1}")
    }

    @Test func `only one character opens the object`() throws {
        let alphabet = try alphabet()
        let schema = try JSONObjectSchema(integerProperties: ["a"], bounds: 1 ... 20)
        let constraint = SchemaConstraint(schema: schema, alphabet: alphabet)
        let opening = Set(constraint.allowedTokens().map { alphabet.spelling(of: $0) })
        #expect(opening.contains(Array("{".utf8)))
        #expect(opening.contains(Array("{\"".utf8)))
        // Whitespace is permitted before the brace, and nothing else is.
        for spelling in opening {
            let first = spelling[0]
            #expect(
                first == UInt8(ascii: "{") || first == 0x20 || first == 0x0A,
                "\(String(decoding: spelling, as: UTF8.self)) may not start a constrained object")
        }
    }

    @Test func `a token with no spelling is never reachable`() throws {
        // Control tokens are how an unconstrained model ends a turn. A
        // constrained one must not be able to: an object half emitted and then
        // abandoned is exactly the failure the constraint exists to remove.
        let alphabet = try alphabet()
        let schema = try JSONObjectSchema(integerProperties: ["a"], bounds: 1 ... 20)
        var constraint = SchemaConstraint(schema: schema, alphabet: alphabet)
        let control = alphabet.vocabularySize - 1
        #expect(alphabet.spelling(of: control).isEmpty)
        while !constraint.isComplete {
            let allowed = constraint.allowedTokens()
            #expect(!allowed.contains(control))
            guard let token = allowed.first else { break }
            try constraint.advance(to: token)
        }
    }

    @Test func `the bounds are enforced digit by digit, not after the fact`() throws {
        // The property that makes bounded integers work at all. After `2` the
        // only legal continuations inside 1...20 are `0` and a terminator; `1`
        // would make 21, which is out of range, and refusing it *then* would
        // leave the model with a committed value it cannot finish.
        let alphabet = try alphabet()
        let schema = try JSONObjectSchema(
            integerProperties: ["a"], bounds: 1 ... 20, whitespaceRun: 0)
        var constraint = SchemaConstraint(schema: schema, alphabet: alphabet)
        for piece in ["{", "\"", "a", "\"", ":", "2"] {
            let token = try #require(Self.pieces.firstIndex(of: piece))
            try constraint.advance(to: token)
        }
        let allowed = Set(
            constraint.allowedTokens().map { String(decoding: alphabet.spelling(of: $0), as: UTF8.self) })
        #expect(allowed.contains("0"), "20 is inside the bounds")
        #expect(allowed.contains("}"), "2 is inside the bounds and may end")
        #expect(!allowed.contains("1"), "21 is outside the bounds")
        #expect(!allowed.contains("5"), "25 is outside the bounds")
        #expect(!allowed.contains("9"))
    }

    @Test func `a value cannot begin with a digit no completion could rescue`() throws {
        let alphabet = try alphabet()
        let schema = try JSONObjectSchema(
            integerProperties: ["a"], bounds: 30 ... 40, whitespaceRun: 0)
        var constraint = SchemaConstraint(schema: schema, alphabet: alphabet)
        for piece in ["{", "\"", "a", "\"", ":"] {
            try constraint.advance(to: try #require(Self.pieces.firstIndex(of: piece)))
        }
        let allowed = Set(
            constraint.allowedTokens().map { String(decoding: alphabet.spelling(of: $0), as: UTF8.self) })
        #expect(allowed.contains("ns: 3") == false)
        #expect(allowed.contains("9") == false, "9 cannot be completed inside 30...40")
        #expect(allowed.contains("0") == false, "a leading zero is not JSON")
        #expect(allowed.contains("-") == false, "the bounds are positive")
        // 3 and 4 both survive: 30..39 and 40.
        #expect(allowed.contains("2") == false)
    }

    @Test func `every property is required and the order is the declared one`() throws {
        let alphabet = try alphabet()
        let schema = try JSONObjectSchema(
            integerProperties: ["a", "b"], bounds: 1 ... 9, whitespaceRun: 0)
        var constraint = SchemaConstraint(schema: schema, alphabet: alphabet)
        for piece in ["{", "\"", "a", "\"", ":", "1"] {
            try constraint.advance(to: try #require(Self.pieces.firstIndex(of: piece)))
        }
        let allowed = Set(
            constraint.allowedTokens().map { String(decoding: alphabet.spelling(of: $0), as: UTF8.self) })
        #expect(allowed.contains(","), "a second property is still owed")
        #expect(!allowed.contains("}"), "closing here would drop a required property")
        #expect(!allowed.contains("\"}"))

        // And after the comma the only key that may follow is `b`.
        try constraint.advance(to: try #require(Self.pieces.firstIndex(of: ",")))
        try constraint.advance(to: try #require(Self.pieces.firstIndex(of: "\"")))
        let keys = Set(
            constraint.allowedTokens().map { String(decoding: alphabet.spelling(of: $0), as: UTF8.self) })
        #expect(keys.contains("b"))
        #expect(!keys.contains("a"))
    }

    @Test func `a token that straddles a decision point is allowed and advances both sides`() throws {
        // `":` is one token in most real vocabularies, and it closes a key and
        // opens a value. A constraint that could only decide per token would
        // have to forbid it, and a vocabulary whose only spelling of `"` is
        // inside such a token would then have no legal path at all.
        let alphabet = try alphabet()
        let schema = try JSONObjectSchema(
            integerProperties: ["a"], bounds: 1 ... 9, whitespaceRun: 0)
        var constraint = SchemaConstraint(schema: schema, alphabet: alphabet)
        for piece in ["{\"", "a"] {
            try constraint.advance(to: try #require(Self.pieces.firstIndex(of: piece)))
        }
        let straddling = try #require(Self.pieces.firstIndex(of: "\":"))
        #expect(constraint.allowedTokens().contains(straddling))
        try constraint.advance(to: straddling)
        let allowed = Set(
            constraint.allowedTokens().map { String(decoding: alphabet.spelling(of: $0), as: UTF8.self) })
        #expect(allowed.contains("1"), "the value should have been opened")
        #expect(!allowed.contains(":"))
    }

    @Test func `whitespace is permitted where JSON permits it and is bounded`() throws {
        let alphabet = try alphabet()
        let schema = try JSONObjectSchema(
            integerProperties: ["a"], bounds: 1 ... 9, whitespaceRun: 2)
        var constraint = SchemaConstraint(schema: schema, alphabet: alphabet)
        let space = try #require(Self.pieces.firstIndex(of: " "))
        try constraint.advance(to: try #require(Self.pieces.firstIndex(of: "{")))
        #expect(constraint.allowedTokens().contains(space))
        try constraint.advance(to: space)
        try constraint.advance(to: space)
        // Bounded, or a constrained model has a legal way never to finish.
        #expect(!constraint.allowedTokens().contains(space))
        #expect(constraint.allowedTokens().contains(try #require(Self.pieces.firstIndex(of: "\""))))
    }

    @Test func `negative values are reachable exactly when the bounds admit them`() throws {
        let alphabet = try alphabet()
        let minus = try #require(Self.pieces.firstIndex(of: "-"))
        for (bounds, reachable) in [(-5 ... 5, true), (1 ... 20, false)] {
            let schema = try JSONObjectSchema(
                integerProperties: ["a"], bounds: bounds, whitespaceRun: 0)
            var constraint = SchemaConstraint(schema: schema, alphabet: alphabet)
            for piece in ["{", "\"", "a", "\"", ":"] {
                try constraint.advance(to: try #require(Self.pieces.firstIndex(of: piece)))
            }
            #expect(constraint.allowedTokens().contains(minus) == reachable, "bounds \(bounds)")
        }
    }

    @Test func `the mask keeps the allowed logits and flattens everything else`() throws {
        let alphabet = try alphabet()
        let schema = try JSONObjectSchema(integerProperties: ["a"], bounds: 1 ... 9)
        let constraint = SchemaConstraint(schema: schema, alphabet: alphabet)
        var logits = (0 ..< alphabet.vocabularySize).map { Float($0) * 0.5 - 3 }
        let original = logits
        try constraint.mask(&logits)

        let allowed = Set(constraint.allowedTokens())
        #expect(!allowed.isEmpty)
        for token in 0 ..< alphabet.vocabularySize {
            if allowed.contains(token) {
                #expect(logits[token] == original[token], "an allowed logit was altered")
            } else {
                #expect(logits[token] == -.infinity)
            }
        }
        // And a masked row is still something a sampler can draw from: the
        // policy's softmax gives the forbidden tokens exactly zero mass.
        let distribution = SamplingPolicy.temperature(1).distribution(from: logits)
        for token in 0 ..< alphabet.vocabularySize where !allowed.contains(token) {
            #expect(distribution[token] == 0)
        }
        #expect(abs(distribution.reduce(0, +) - 1) < 1e-5)
    }

    @Test func `a row of the wrong width is refused rather than partly masked`() throws {
        let alphabet = try alphabet()
        let schema = try JSONObjectSchema(integerProperties: ["a"], bounds: 1 ... 9)
        let constraint = SchemaConstraint(schema: schema, alphabet: alphabet)
        var logits = [Float](repeating: 0, count: alphabet.vocabularySize - 1)
        #expect(throws: EngineError.self) { try constraint.mask(&logits) }
    }

    @Test func `a vocabulary that cannot spell the object says so instead of hanging`() throws {
        // The failure mode a caller has to be able to diagnose: a vocabulary
        // with no quote character has no legal continuation at step two, and
        // "no legal token" must be an error rather than a row of negative
        // infinities that the sampler draws arbitrarily from.
        let alphabet = try TokenAlphabet(strings: [0: "{", 1: "x"], vocabularySize: 2)
        let schema = try JSONObjectSchema(
            integerProperties: ["a"], bounds: 1 ... 9, whitespaceRun: 0)
        var constraint = SchemaConstraint(schema: schema, alphabet: alphabet)
        try constraint.advance(to: 0)
        #expect(constraint.allowedTokens().isEmpty)
        var logits: [Float] = [0, 0]
        #expect(throws: EngineError.self) { try constraint.mask(&logits) }
    }

    @Test func `a schema with a duplicate or empty key is refused at construction`() throws {
        #expect(throws: EngineError.self) {
            try JSONObjectSchema(integerProperties: ["a", "a"], bounds: 1 ... 9)
        }
        #expect(throws: EngineError.self) {
            try JSONObjectSchema(integerProperties: [""], bounds: 1 ... 9)
        }
        #expect(throws: EngineError.self) {
            try JSONObjectSchema(integerProperties: [], bounds: 1 ... 9)
        }
        #expect(throws: EngineError.self) {
            try JSONObjectSchema(integerProperties: ["needs \"escaping\""], bounds: 1 ... 9)
        }
    }

    @Test func `the appraisal shape RPStudio asks for is reachable and closes`() throws {
        // The actual thing this feature exists for: one integer per axis on the
        // domain's own 1...20 scale, every axis required.
        let alphabet = try alphabet()
        let schema = try JSONObjectSchema(
            integerProperties: ["a", "b", "ab"], bounds: 1 ... 20, whitespaceRun: 1)
        var generator = SeededGenerator(seed: 4)
        let emitted = try run(schema, alphabet) { allowed in
            allowed[Int(generator.next() % UInt64(allowed.count))]
        }
        // Whitespace is permitted, so the document may open with some; what
        // matters is that it is one object and nothing else.
        let rendered = text(emitted, alphabet).trimmingCharacters(in: .whitespacesAndNewlines)
        #expect(rendered.hasPrefix("{"))
        #expect(rendered.hasSuffix("}"))
        for key in ["\"a\"", "\"b\"", "\"ab\""] {
            #expect(rendered.contains(key), "\(rendered) is missing \(key)")
        }
        // And it is JSON a parser accepts, with values inside the bounds.
        let data = Data(rendered.utf8)
        let decoded = try JSONDecoder().decode([String: Int].self, from: data)
        #expect(decoded.keys.sorted() == ["a", "ab", "b"])
        #expect(decoded.values.allSatisfy { (1 ... 20).contains($0) })
    }
}
