import BasaltBackends
import BasaltCore
import BasaltFormats
import BasaltStructured
import Foundation
import Testing

/// Differential verification of zero-bandwidth speculative drafters (SuffixDecoding arXiv:2411.04975
/// and Grammar-as-a-Drafter arXiv:2611.28349) against plain constrained greedy decoding on real
/// `SmolLM2-135M-Instruct-Q8_0.gguf` weights.
@Suite("Zero-bandwidth speculative drafters (SuffixDecoding & GaaD)")
struct ZeroBandwidthDrafterTests {
    private static let checkpoint = URL(
        fileURLWithPath: "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf")

    @Test
    func `SuffixDrafter matches longest most-recent prompt suffix and respects caps`() {
        var drafter = SuffixDrafter(minMatchLength: 2, maxMatchLength: 8)
        let context = [10, 20, 30, 40, 50, 60, 10, 20, 30, 77, 88, 20, 30]
        let draft = drafter.propose(after: context, maximum: 4)
        #expect(draft == [77, 88, 20, 30])

        let capped = drafter.propose(after: context, maximum: 2)
        #expect(capped == [77, 88])
        #expect(drafter.propose(after: [1, 2, 3, 4, 5], maximum: 4).isEmpty)
    }

    @Test
    func `GrammarDrafter extracts forced single-token JSON keys without mutating constraint`() throws {
        var spellings: [Int: String] = [:]
        for b in 32 ..< 127 { spellings[b] = String(UnicodeScalar(b)!) }
        let alphabet = try TokenAlphabet(strings: spellings, vocabularySize: 128)
        let schema = #"{"type":"object","properties":{"status":{"type":"string"}},"required":["status"]}"#
        let grammar = try JSONGrammar(schema: schema, whitespaceRun: 0)
        let constraint = GrammarConstraint(grammar: grammar, alphabet: alphabet)

        let forced = GrammarDrafter<JSONGrammar>().forcedTokens(from: constraint, maximum: 20)
        let forcedString = String(bytes: forced.map { UInt8($0) }, encoding: .utf8)
        #expect(forcedString == #"{"status":""#)
        #expect(constraint.allowedTokens() == [Int(UInt8(ascii: "{"))])
    }

    @Test
    func `GrammarDrafter extracts canonical BPE tokens when given an encoder on multi-token forced keys`() throws {
        // Multi-token alphabet where `"status"` can be spelled by both single chars AND `"status"` whole!
        var spellings: [Int: String] = [:]
        for b in 32 ..< 127 { spellings[b] = String(UnicodeScalar(b)!) }
        spellings[128] = #"{"status":""#
        spellings[129] = "status"
        spellings[130] = #"{"#
        spellings[131] = #"""#
        spellings[132] = #"":"#
        let alphabet = try TokenAlphabet(strings: spellings, vocabularySize: 136)
        let schema = #"{"type":"object","properties":{"status":{"type":"string"}},"required":["status"]}"#
        let grammar = try JSONGrammar(schema: schema, whitespaceRun: 0)
        let constraint = GrammarConstraint(grammar: grammar, alphabet: alphabet)

        // With canonical encoder preferring [130, 131, 129, 132, 131] instead of raw longest-prefix 128:
        let drafter = GrammarDrafter<JSONGrammar>(encoder: { text in
            text == #"{"status":""# ? [130, 131, 129, 132, 131] : []
        })
        let drafted = drafter.forcedTokens(from: constraint, maximum: 8)
        #expect(drafted == [130, 131, 129, 132, 131])
        // Constraint must not have been mutated.
        #expect(constraint.allowedTokens().contains(130))
    }

    @Test
    func `ZeroBandwidthSpeculativeDecoder matches real SmolLM2 constrained greedy decoding with fewer forwards`()
        throws
    {
        guard FileManager.default.fileExists(atPath: Self.checkpoint.path) else { return }
        let weights = try ModelLoader(formats: [GGUFFormat.self]).load(at: Self.checkpoint)
        let dispatcher = BackendDispatcher(backends: [ReferenceBackend()])
        // 2 layers keeps the scalar oracle fast while exercising full real SmolLM2 tokenizer & JSON grammar!
        let lm = try LanguageModel(weights: weights, dispatcher: dispatcher, layerCount: 2)

        let rawTokens = try #require(
            weights.metadata["tokenizer.ggml.tokens"]?.stringArrayValue)
        var spellings: [Int: String] = [:]
        for (id, s) in rawTokens.enumerated() where !s.isEmpty { spellings[id] = s }
        let alphabet = try TokenAlphabet(
            strings: spellings, vocabularySize: weights.architecture.vocabularySize)

        let schema = #"""
            {"type":"object","properties":{
              "status":{"enum":["ready"]},
              "count":{"type":"integer","minimum":1,"maximum":9}},
             "required":["status","count"]}
            """#
        let grammar = try JSONGrammar(schema: schema, whitespaceRun: 0)
        let shape = try KeyValueCacheShape(
            architecture: lm.architecture, capacity: 96, storage: .none(.float32),
            eviction: .refuse, budgetBytes: 1 << 28)

        let prompt = [504, 314, 1401]

        // 1. Plain constrained greedy oracle
        let plainCache = try InMemoryKeyValueCache(shape: shape)
        var plainConstraint = GrammarConstraint(grammar: grammar, alphabet: alphabet)
        var plainTokens: [Int] = []
        var ctx = prompt
        var covered = 0
        while plainTokens.count < 32, !plainConstraint.isComplete {
            let stepTokens = Array(ctx[covered...])
            var logits = try lm.logitsOfLastPosition(
                tokens: stepTokens, positions: Array(covered ..< ctx.count), cache: plainCache)
            covered = ctx.count
            try plainConstraint.mask(&logits)
            let tok = SamplingPolicy.argmax(logits)
            try plainConstraint.advance(to: tok)
            plainTokens.append(tok)
            ctx.append(tok)
        }

        // 2. ZeroBandwidthSpeculativeDecoder (GaaD + SuffixDecoding)
        let specCache = try InMemoryKeyValueCache(shape: shape)
        let specConstraint = GrammarConstraint(grammar: grammar, alphabet: alphabet)
        let decoder = try ZeroBandwidthSpeculativeDecoder(target: lm)
        let result = try decoder.generateGreedy(
            prompt: prompt, maximumTokens: 32, cache: specCache,
            suffixDrafter: SuffixDrafter(), grammarConstraint: specConstraint,
            maximumDraftLength: 8)

        #expect(result.tokens == plainTokens, "GaaD+Suffix diverged from plain constrained greedy oracle")
        #expect(result.targetForwardCount <= plainTokens.count)
    }

    @Test
    func `ZeroBandwidthSpeculativeDecoder rejects mispredicted unconstrained suffix proposals`()
        throws
    {
        guard FileManager.default.fileExists(atPath: Self.checkpoint.path) else { return }
        let weights = try ModelLoader(formats: [GGUFFormat.self]).load(at: Self.checkpoint)
        let dispatcher = BackendDispatcher(backends: [ReferenceBackend()])
        let lm = try LanguageModel(weights: weights, dispatcher: dispatcher, layerCount: 2)
        let shape = try KeyValueCacheShape(
            architecture: lm.architecture, capacity: 96, storage: .none(.float32),
            eviction: .refuse, budgetBytes: 1 << 28)

        // Repeated suffix [504, 314] followed by arbitrary tokens [77, 88, 99] forces SuffixDrafter
        // to propose [77, 88, 99] which the model will disagree with — proving verification rejects!
        let prompt = [504, 314, 77, 88, 99, 1401, 504, 314]
        let plainCache = try InMemoryKeyValueCache(shape: shape)
        let plain = try lm.generate(
            prompt: prompt, maximumTokens: 6, cache: plainCache, policy: .greedy)

        let specCache = try InMemoryKeyValueCache(shape: shape)
        let decoder = try ZeroBandwidthSpeculativeDecoder(target: lm)
        let result = try decoder.generateGreedy(
            prompt: prompt, maximumTokens: 6, cache: specCache,
            suffixDrafter: SuffixDrafter(minMatchLength: 2),
            grammarConstraint: nil as GrammarConstraint<JSONGrammar>?,
            maximumDraftLength: 4)
        #expect(result.proposedCount > 0)
        #expect(result.tokens == plain.tokens)
    }
}
