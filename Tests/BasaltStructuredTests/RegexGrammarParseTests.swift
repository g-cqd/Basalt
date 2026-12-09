import BasaltCore
import BasaltStructured
import Testing

/// Pattern-string compilation and hostile-input bounds for `RegexGrammar(pattern:)`.
@Suite("RegexGrammar pattern parser")
struct RegexGrammarParseTests {
    private func matches(_ pattern: String, _ text: String) throws -> Bool {
        let grammar = try RegexGrammar(pattern: pattern)
        var state = grammar.initialState
        for byte in text.utf8 {
            guard let next = grammar.step(state, byte) else { return false }
            state = next
        }
        return grammar.isComplete(state)
    }

    @Test func `compiles alternation, groups, classes, shorthands and quantifiers`() throws {
        #expect(try matches(#"(yes|no)"#, "yes"))
        #expect(try matches(#"(yes|no)"#, "no"))
        #expect(try !matches(#"(yes|no)"#, "maybe"))

        #expect(try matches(#"\d{4}-\d{2}-\d{2}"#, "2026-12-09"))
        #expect(try !matches(#"\d{4}-\d{2}-\d{2}"#, "26-12-09"))

        #expect(try matches(#"[A-Z][a-z]+(?: \d{1,3})?"#, "Paris 42"))
        #expect(try matches(#"[A-Z][a-z]+(?: \d{1,3})?"#, "Lyon"))
        #expect(try !matches(#"[A-Z][a-z]+(?: \d{1,3})?"#, "paris"))

        #expect(try matches(#"[^0-9]+"#, "hello!"))
        #expect(try !matches(#"[^0-9]+"#, "hello2"))
    }

    @Test func `rejects empty, oversized, deeply nested, excessive repetition and malformed patterns`() {
        #expect(throws: RegexGrammarError.emptyPattern) { _ = try RegexGrammar(pattern: "") }
        let huge = String(repeating: "a", count: RegexGrammar.maxPatternBytes + 1)
        #expect(throws: RegexGrammarError.patternTooLong(actual: huge.count, limit: RegexGrammar.maxPatternBytes)) {
            _ = try RegexGrammar(pattern: huge)
        }
        let deep =
            String(repeating: "(", count: RegexGrammar.maxNestingDepth + 1)
            + "a" + String(repeating: ")", count: RegexGrammar.maxNestingDepth + 1)
        #expect(throws: RegexGrammarError.nestingTooDeep(limit: RegexGrammar.maxNestingDepth)) {
            _ = try RegexGrammar(pattern: deep)
        }
        #expect(throws: RegexGrammarError.repetitionTooLarge(actual: 500, limit: RegexGrammar.maxRepetitionCount)) {
            _ = try RegexGrammar(pattern: "a{500}")
        }
        #expect(throws: RegexGrammarError.self) { _ = try RegexGrammar(pattern: "[z-a]") }
        #expect(throws: RegexGrammarError.self) { _ = try RegexGrammar(pattern: "(abc") }
        #expect(throws: RegexGrammarError.self) { _ = try RegexGrammar(pattern: "*abc") }
    }
}
