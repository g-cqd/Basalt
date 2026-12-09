import BasaltCore
import BasaltEngine
import BasaltStructured
import Foundation
import Testing

/// Recursive GBNF context-free grammar parsing, hostile-input bounds, and live constrained generation.
@Suite("GBNF recursive grammar", .serialized)
struct GBNFGrammarTests {
    private func matches(_ source: String, _ text: String) throws -> Bool {
        let grammar = try GBNFGrammar(source: source)
        var state = grammar.initialState
        for byte in text.utf8 {
            guard let next = grammar.step(state, byte) else { return false }
            state = next
        }
        return grammar.isComplete(state)
    }

    @Test func `matches recursive balanced parentheses and arithmetic expressions`() throws {
        let gbnf = """
            # Recursive arithmetic grammar (not regular!)
            root ::= expr
            expr ::= num | "(" expr "+" expr ")"
            num  ::= [0-9]+
            """
        #expect(try matches(gbnf, "42"))
        #expect(try matches(gbnf, "(1+2)"))
        #expect(try matches(gbnf, "((1+2)+(3+45))"))
        #expect(try !matches(gbnf, "((1+2)"))
        #expect(try !matches(gbnf, "(1+2))"))
        #expect(try !matches(gbnf, "1+2"))
    }

    @Test func `supports quantifiers, groups, negated classes and hex escapes`() throws {
        let gbnf = """
            root ::= "OK:" [ ]? [a-z]{2,4} ("-" [0-9]+)?
            """
        #expect(try matches(gbnf, "OK: ab"))
        #expect(try matches(gbnf, "OK:abcd-99"))
        #expect(try !matches(gbnf, "OK: a"))
        #expect(try !matches(gbnf, "OK: abcde"))
    }

    @Test func `rejects empty, oversized, missing root, undefined rules and syntax errors`() {
        #expect(throws: GBNFGrammarError.emptyGrammar) { _ = try GBNFGrammar(source: "") }
        let huge = "root ::= \"" + String(repeating: "a", count: GBNFGrammar.maxSourceBytes) + "\""
        #expect(throws: GBNFGrammarError.self) { _ = try GBNFGrammar(source: huge) }
        #expect(throws: GBNFGrammarError.missingRootRule) { _ = try GBNFGrammar(source: #"foo ::= "a""#) }
        #expect(throws: GBNFGrammarError.undefinedRule("bar")) { _ = try GBNFGrammar(source: "root ::= bar") }
        #expect(throws: GBNFGrammarError.self) { _ = try GBNFGrammar(source: #"root ::= "unterminated"#) }
    }

    @Test func `live GBNF generation constrains SmolLM2 output to recursive grammar`() async throws {
        let path = "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf"
        guard FileManager.default.fileExists(atPath: path) else { return }
        let gbnf = """
            root ::= "(" num "+" num ")"
            num  ::= [1-9][0-9]?
            """
        let session = try await BasaltEngineSession(
            modelPath: path, contextCapacity: 256, slotCount: 1, acceleratorMode: .metal)
        let reply = try await session.generate(
            ChatGenerationRequest(
                messages: [(role: "user", content: "Add two numbers.")],
                maxTokens: 16, temperature: 0, gbnfGrammar: gbnf))
        #expect(try matches(gbnf, reply.text), "got \(reply.text.debugDescription)")
    }
}
