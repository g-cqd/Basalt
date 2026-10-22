import AemiJSON
import BasaltBackends
import BasaltCore
import BasaltFormats
import Foundation
import Testing

@testable import BasaltStructured

/// The gate: a real checkpoint writing a document its schema describes, judged by AemiJSON. Everything below the
/// grammar is exercised at once: the vocabulary read from the checkpoint, the trie over it, the mask on a real
/// logit row, the sampler, and the stop when the document is complete. The reference backend is scalar and slow,
/// so the run is short, and the test is cancelled with its path when the checkpoint is not on this machine.
@Suite("JSON generation")
struct JSONGenerationTests {
    private static let checkpoint = URL(fileURLWithPath: "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf")

    private static let schema = #"""
        {"type":"object","properties":{
          "tool":{"enum":["search","read","write"]},
          "arguments":{"type":"object","properties":{
            "query":{"type":"string","maxLength":16},"limit":{"type":"integer","minimum":1,"maximum":50}},
            "required":["query","limit"]}},
         "required":["tool","arguments"]}
        """#

    /// Taken from the checkpoint's header, as the object-schema run does: the strings used as their UTF-8, which
    /// is exact for the ASCII a document's structure and these values are made of.
    private func alphabet(_ weights: ModelWeights) throws -> TokenAlphabet {
        let tokens = try #require(
            weights.metadata["tokenizer.ggml.tokens"]?.stringArrayValue, "the fixture has no embedded vocabulary")
        var spellings: [Int: String] = [:]
        for (identifier, spelling) in tokens.enumerated() where !spelling.isEmpty {
            spellings[identifier] = spelling
        }
        return try TokenAlphabet(strings: spellings, vocabularySize: weights.architecture.vocabularySize)
    }

    @Test func `a real model constrained to a schema writes a document AemiJSON validates`() async throws {
        guard FileManager.default.fileExists(atPath: Self.checkpoint.path) else {
            try Test.cancel("fixture missing: \(Self.checkpoint.path)")
        }
        let weights = try ModelLoader(formats: [GGUFFormat.self]).load(at: Self.checkpoint)
        let (dispatcher, _) = BackendDispatcher.discovering([ReferenceBackend.self])
        let model = try LanguageModel(weights: weights, dispatcher: dispatcher)
        let alphabet = try alphabet(weights)
        let grammar = try JSONGrammar(schema: Self.schema, whitespaceRun: 1)
        let cache = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(architecture: model.architecture, capacity: 160, budgetBytes: 1 << 30))

        let clock = ContinuousClock()
        var tokens: [Int] = []
        let elapsed = try await clock.measure {
            let stream = try model.stream(
                prompt: [504, 314, 1401, 322, 260, 1234],
                options: GenerationOptions(maximumTokens: 96, policy: .greedy), cache: cache,
                constraint: GrammarConstraint(grammar: grammar, alphabet: alphabet))
            for try await token in stream { tokens.append(token) }
            #expect(stream.outcome.reason == .constraintSatisfied, "the document did not finish")
        }
        let bytes = tokens.flatMap { alphabet.spelling(of: $0) }
        let text = String(decoding: bytes, as: UTF8.self)
        print("[json generation] \(tokens.count) tokens in \(elapsed): \(text)")

        let document = try AemiJSON.parse(bytes)
        let schema = try JSONSchema(parsing: Self.schema)
        let result = schema.validate(document.root)
        #expect(result.isValid, "AemiJSON rejects what the grammar allowed: \(result.errors) in \(text)")

        // Replayed against a fresh constraint: every token was legal where it landed.
        var replay = GrammarConstraint(grammar: grammar, alphabet: alphabet)
        for (step, token) in tokens.enumerated() {
            #expect(replay.allowedTokens().contains(token), "token \(token) at step \(step) was not permitted")
            try replay.advance(to: token)
        }
        #expect(replay.isComplete)
    }
}
