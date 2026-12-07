import BasaltCore
import Foundation
import Testing

@testable import BasaltCore
@testable import BasaltStructured

/// The grammar as a decoding constraint over a vocabulary: which tokens it allows, that the trie finds exactly
/// the ones a brute-force scan would, and what a mask costs. Cost is a first-class result here, because a
/// constraint that is right and slower than the decode step it gates is a regression.
@Suite("JSON constraint")
struct JSONConstraintTests {
    typealias Fixtures = JSONGrammarFixtures

    /// A vocabulary shaped like a real one: every single byte, the pieces JSON is made of, and many words built
    /// from shared syllables, with and without a leading space, so prefixes are shared as they are in BPE.
    static func vocabulary(size: Int, seed: UInt64) -> [Int: [UInt8]] {
        var rng = SeededGenerator(seed: seed)
        var seen = Set<[UInt8]>()
        var spellings: [Int: [UInt8]] = [:]
        func add(_ bytes: [UInt8]) {
            guard !bytes.isEmpty, seen.insert(bytes).inserted else { return }
            spellings[spellings.count] = bytes
        }
        for byte in 0 ... 255 { add([UInt8(byte)]) }
        // `|`-separated because several pieces are spaces or punctuation.
        let pieces =
            "{\"|\":|\",\"|\"}|},|[\"|\"]|,\"|true|false|null|name|age|kind|cat|dog|bird|inner|tags|score|ok|nothing"
            + "| |  |\n|12|-1|0.5|e+|\\n|\\u00|é|日本|😀"
        for piece in pieces.split(separator: "|", omittingEmptySubsequences: false) { add(Array(piece.utf8)) }
        let letters = Array("abcdefghijklmnopqrstuvwxyz")
        let syllables = (0 ..< 700)
            .map { _ in
                String(
                    (0 ..< Int.random(in: 1 ... 4, using: &rng)).compactMap { _ in letters.randomElement(using: &rng) })
            }
        while spellings.count < size {
            let parts = (0 ..< Int.random(in: 1 ... 3, using: &rng))
                .compactMap { _ in syllables.randomElement(using: &rng) }
            add(Array((Bool.random(using: &rng) ? " " : "").utf8) + Array(parts.joined().utf8))
        }
        return spellings
    }

    /// `value` to `places` decimals, spelled by hand: `String(format:)` is an unsafe variadic.
    static func rounded(_ value: Double, _ places: Int) -> String {
        var scale = 1.0
        for _ in 0 ..< places { scale *= 10 }
        let scaled = Int((value * scale).rounded())
        let digits = String(Swift.abs(scaled))
        let padded = String(repeating: "0", count: Swift.max(places + 1 - digits.count, 0)) + digits
        let whole = padded.dropLast(places)
        return (scaled < 0 ? "-" : "") + whole + (places > 0 ? "." + padded.suffix(places) : "")
    }

    static func alphabet(size: Int = 4000, seed: UInt64 = 3) throws -> TokenAlphabet {
        try TokenAlphabet(spellings: vocabulary(size: size, seed: seed), vocabularySize: size + 1)
    }

    @Test func `the trie finds exactly the tokens a scan of every spelling would`() throws {
        let alphabet = try Self.alphabet()
        var rng = SeededGenerator(seed: 17)
        for (name, shape) in Fixtures.shapes {
            let grammar = try Fixtures.grammar(shape)
            for _ in 0 ..< 12 {
                var state = grammar.initialState
                // Walk part of the way through a document, so the states checked are real ones.
                let prefix = Array(shape.instance(using: &rng, spaced: true).utf8)
                let cut = Int.random(in: 0 ... prefix.count, using: &rng)
                for byte in prefix.prefix(cut) { state = grammar.step(state, byte) ?? state }
                guard !grammar.isComplete(state) else { continue }
                let trie = alphabet.trie.allowedTokens(from: state, under: grammar).map(Int.init)
                var constraint = GrammarConstraint(grammar: grammar, alphabet: alphabet)
                constraint.state = state
                let fast = constraint.allowedTokens()
                let scan = (0 ..< alphabet.vocabularySize)
                    .filter {
                        grammar.consume(state, alphabet.spelling(of: $0)) != nil
                    }
                #expect(trie == scan, "\(name) after \(String(decoding: prefix.prefix(cut), as: UTF8.self))")
                #expect(fast == scan, "fast StringBodyIndex disagrees with scan on \(name)")
            }
        }
    }

    /// Draws a token at random from what the constraint allows, until it says it is complete: every document
    /// built this way is valid by AemiJSON, whatever the vocabulary splits it into.
    @Test func `a constrained generation over a vocabulary always writes a valid document`() throws {
        let alphabet = try Self.alphabet()
        var rng = SeededGenerator(seed: 29)
        var finished = 0
        for (name, shape) in Fixtures.shapes {
            let grammar = try Fixtures.grammar(shape)
            for _ in 0 ..< 25 {
                var constraint = GrammarConstraint(grammar: grammar, alphabet: alphabet)
                var bytes: [UInt8] = []
                for _ in 0 ..< 300 where !constraint.isComplete {
                    var logits = [Float](repeating: 0, count: alphabet.vocabularySize)
                    try constraint.mask(&logits)
                    let allowed = logits.indices.filter { logits[$0] > -.infinity }
                    #expect(allowed == constraint.allowedTokens(), "mask and allowed set disagree")
                    guard let token = allowed.randomElement(using: &rng) else {
                        Issue.record("\(name) dead-ended")
                        break
                    }
                    try constraint.advance(to: token)
                    bytes += alphabet.spelling(of: token)
                }
                guard constraint.isComplete else { continue }
                finished += 1
                #expect(Fixtures.isValid(bytes, shape), "\(name): \(String(decoding: bytes, as: UTF8.self))")
            }
        }
        #expect(finished > 20, "too few generations finished: \(finished)")
    }

    @Test func `a token the schema forbids cannot be advanced to`() throws {
        let alphabet = try Self.alphabet()
        var constraint = GrammarConstraint(grammar: try Fixtures.grammar(Fixtures.list), alphabet: alphabet)
        let letter = try #require(
            (0 ..< alphabet.vocabularySize).first { alphabet.spelling(of: $0) == Array("e".utf8) })
        #expect(throws: EngineError.self) { try constraint.advance(to: letter) }
    }

    /// Inside a string with no length bound every byte is the same state, so a long string costs one mask.
    @Test func `a long unbounded string reuses one mask`() throws {
        let alphabet = try Self.alphabet()
        let grammar = try JSONGrammar(schema: #"{"type":"array","items":{"type":"string"},"minItems":1,"maxItems":1}"#)
        var constraint = GrammarConstraint(grammar: grammar, alphabet: alphabet)
        var rng = SeededGenerator(seed: 13)
        let quote = try #require((0 ..< alphabet.vocabularySize).first { alphabet.spelling(of: $0) == [0x22] })
        let bracket = try #require((0 ..< alphabet.vocabularySize).first { alphabet.spelling(of: $0) == [0x5B] })
        try constraint.advance(to: bracket)
        try constraint.advance(to: quote)
        let words = (0 ..< alphabet.vocabularySize)
            .filter { token in
                let spelling = alphabet.spelling(of: token)
                return !spelling.isEmpty && spelling.allSatisfy { $0 >= 0x61 && $0 <= 0x7A }
            }
        for _ in 0 ..< 400 {
            _ = constraint.allowedTokens()
            try constraint.advance(to: try #require(words.randomElement(using: &rng)))
        }
        #expect(constraint.cachedStateCount <= 4, "\(constraint.cachedStateCount) states for one string")
    }

    // MARK: Cost

    /// How much slower unoptimised code runs this, so a debug `swift test` holds the same margin a release run does.
    ///
    /// Measured on an M3 (2026-12-07), worst cold mask and the cached mask: 0.65 and 0.042 ms optimised, 16 and
    /// 10.4 ms unoptimised — generic grammar steps and per-token loops that only the optimiser specializes and
    /// vectorizes. The release ceilings are the ones that mean something; a debug run keeps the same order of
    /// magnitude over its own measurements, which still catches what the ceilings exist for (the full trie walk
    /// `StringBodyIndex` replaced cost ~136 ms optimised, seconds unoptimised).
    #if DEBUG
        static let unoptimisedFactor = 20.0
    #else
        static let unoptimisedFactor = 1.0
    #endif

    /// The numbers the design exists for, printed so a run records them. The ceilings are an order of magnitude
    /// over what was measured, to catch a regression and not to pin a machine: 10 ms for a cold mask and 5 ms for a
    /// cached one, optimised, scaled by ``unoptimisedFactor`` in a debug build.
    @Test func `what a mask costs over a 128k vocabulary`() throws {
        let size = 128_000
        let alphabet = try Self.alphabet(size: size, seed: 7)
        let grammar = try Fixtures.grammar(Fixtures.toolCall)
        func state(after text: String) throws -> JSONGrammar.State {
            try #require(Fixtures.run(grammar, Array(text.utf8)))
        }
        let clock = ContinuousClock()
        func milliseconds(_ body: () -> Void) -> Double {
            let elapsed = clock.measure(body)
            return Double(elapsed.components.seconds) * 1000 + Double(elapsed.components.attoseconds) / 1e15
        }
        let cases: [(String, String)] = [
            ("structural: after `{`, expecting a key", "{"),
            ("an enumeration: inside `\"tool\":\"`", #"{"tool":""#),
            ("a bounded integer: after `\"limit\":`", #"{"tool":"read","arguments":{"query":"q","limit":"#),
            ("an unbounded string body", #"{"tool":"read","arguments":{"query":""#)
        ]
        var report = "[mask cost] \(alphabet.vocabularySize) tokens, \(alphabet.trie.nodeCount) trie nodes\n"
        for (label, prefix) in cases {
            let here = try state(after: prefix)
            var allowed = 0
            let cold = milliseconds {
                var probe = GrammarConstraint(grammar: grammar, alphabet: alphabet)
                probe.state = here
                allowed = probe.allowedTokens().count
            }
            let flat = milliseconds {
                _ = (0 ..< alphabet.vocabularySize).filter { grammar.consume(here, alphabet.spelling(of: $0)) != nil }
            }
            report +=
                "  \(label): \(allowed) allowed, cold mask \(Self.rounded(cold, 3)) ms, "
                + "flat scan \(Self.rounded(flat, 2)) ms\n"
            #expect(cold < 10 * Self.unoptimisedFactor, "\(label): a cold mask took \(cold) ms")
        }
        let constraint = GrammarConstraint(grammar: grammar, alphabet: alphabet)
        var logits = [Float](repeating: 0, count: alphabet.vocabularySize)
        try constraint.mask(&logits)
        logits = [Float](repeating: 0, count: alphabet.vocabularySize)
        let warm = milliseconds { try? constraint.mask(&logits) }
        report += "  a cached mask, including the logit row: \(Self.rounded(warm, 3)) ms\n"
        print(report)
        #expect(warm < 5 * Self.unoptimisedFactor, "a cached mask took \(warm) ms")
    }
}
