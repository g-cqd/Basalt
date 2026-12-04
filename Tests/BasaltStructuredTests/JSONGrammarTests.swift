import AemiKernel
import BasaltCore
import Foundation
import Testing

@testable import BasaltStructured

/// A constrained sampler's guarantee is that an invalid document is unreachable, so these tests are about
/// soundness: nothing the grammar accepts may be invalid JSON or break the schema. The judge is AemiJSON, whose
/// strict RFC 8259 parser and JSON Schema validator say what is valid and what conforms, and AemiKernel, which
/// says what a well-formed UTF-8 string is. Documents are generated and then mutated, because a hand-picked list
/// of invalid examples only finds the cases someone thought of.
@Suite("JSON grammar")
struct JSONGrammarTests {
    typealias Fixtures = JSONGrammarFixtures

    @Test func `a valid document is accepted byte by byte and complete only at the end`() throws {
        let grammar = try Fixtures.grammar(Fixtures.everything)
        let document =
            #"{"name":"Ada","age":36,"kind":"cat","ok":true,"score":-1.5e2,"tags":["a","bc"],"nothing":null,"inner":{"x":-3,"y":false}}"#
        var state = grammar.initialState
        for (index, byte) in Array(document.utf8).enumerated() {
            #expect(!grammar.isComplete(state), "complete before the end, at byte \(index)")
            state = try #require(grammar.step(state, byte), "refused byte \(index) of \(document)")
        }
        #expect(grammar.isComplete(state))
        #expect(Fixtures.isValid(Array(document.utf8), Fixtures.everything), "the oracle disagrees about the fixture")
    }

    @Test func `every generated instance of every schema is accepted`() throws {
        var rng = SeededGenerator(seed: 11)
        for (name, shape) in Fixtures.shapes {
            let grammar = try Fixtures.grammar(shape)
            for _ in 0 ..< 400 {
                let text = shape.instance(using: &rng, spaced: true)
                #expect(
                    Fixtures.isValid(Array(text.utf8), shape),
                    "\(name): the generator wrote an invalid instance \(text)")
                #expect(Fixtures.accepts(grammar, text), "\(name) refused its own instance: \(text)")
            }
        }
    }

    @Test(arguments: [
        #"{"name":"x"}"#, #"{"nom":"x","age":1}"#, #"{"name":"x","age":1,}"#, #"[1,2,"#, "[1,2,3,4,5]", "[1 2]",
        #"{"tool":"fetch","arguments":{"query":"q","limit":1}}"#,
        #"{"tool":"read","arguments":{"query":"q","limit":0}}"#,
        #"{"tool":"read","arguments":{"query":"q","limit":007}}"#,
        #"{"tool":"read","arguments":{"query":"a\x"}}"#,
        "{\"tool\":\"read\",\"arguments\":{\"query\":\"line\nbreak\",\"limit\":1}}",
        #"{"tool":"read","arguments":{"query":"q","limit":1}} "#
    ])
    func `a document that breaks the schema is refused`(text: String) throws {
        let tool = try Fixtures.grammar(Fixtures.toolCall, whitespaceRun: 0)
        let list = try Fixtures.grammar(Fixtures.list, whitespaceRun: 0)
        #expect(!Fixtures.accepts(tool, text) && !Fixtures.accepts(list, text), "\(text)")
    }

    // MARK: Strings

    private func stringGrammar(minimum: Int = 0, maximum: Int? = nil) throws -> JSONGrammar {
        try Fixtures.grammar(.array(.string(minimum: minimum, maximum: maximum), minimum: 1, maximum: 1))
    }

    /// The grammar's idea of a well-formed string is AemiKernel's. Every two-byte sequence, exhaustively, and a
    /// large sample of three and four, against the validator the whole ecosystem trusts.
    @Test func `a string accepts exactly the UTF-8 AemiKernel accepts`() throws {
        let grammar = try stringGrammar()
        func agree(_ content: [UInt8]) -> Bool {
            let mine = Fixtures.accepts(grammar, [0x5B, 0x22] + content + [0x22, 0x5D])
            let theirs = UTF8Validation.firstInvalidByte(content) == nil
            return mine == theirs
        }
        for lead in 0x80 ... 0xFF {
            #expect(agree([UInt8(lead)]), "disagree on the single byte \(lead)")
            for second in 0x80 ... 0xFF {
                #expect(agree([UInt8(lead), UInt8(second)]), "disagree on \(lead) \(second)")
            }
        }
        var rng = SeededGenerator(seed: 5)
        for _ in 0 ..< 60_000 {
            let lead = UInt8.random(in: 0xE0 ... 0xF4, using: &rng)
            let tail = (0 ..< (lead >= 0xF0 ? 3 : 2)).map { _ in UInt8.random(in: 0x7F ... 0xC0, using: &rng) }
            let bytes = [lead] + tail
            #expect(agree(bytes), "disagree on \(bytes.map { String($0, radix: 16) })")
        }
    }

    /// The property that keeps a sampler from being trapped: after any prefix of a UTF-8 sequence the grammar
    /// accepts, some completion exists, so the next allowed set is never empty.
    @Test func `a started character can always be finished`() throws {
        let grammar = try stringGrammar()
        for lead in 0xC0 ... 0xFF {
            guard
                let first = grammar.step(
                    try #require(Fixtures.run(grammar, [0x5B, 0x22])), UInt8(lead))
            else { continue }
            var states = [first]
            while let state = states.popLast() {
                let next = (0x80 ... 0xBF).compactMap { grammar.step(state, UInt8($0)) }
                if case .string(let string) = state.mode, case .body = string.phase { continue }
                #expect(!next.isEmpty, "a prefix led by \(lead) has no continuation")
                states.append(contentsOf: next.prefix(1))
            }
        }
    }

    @Test func `escapes are accepted only in their real forms`() throws {
        let grammar = try stringGrammar()
        for good in [#"\""#, #"\\"#, #"\/"#, #"\b\f\n\r\t"#, #"\u00e9"#, #"\ud7ff"#, #"\ue000"#, #"\uABCD"#] {
            #expect(Fixtures.accepts(grammar, "[\"\(good)\"]"), "\(good)")
            #expect(
                Fixtures.isValid(
                    Array("[\"\(good)\"]".utf8), .array(.string(minimum: 0, maximum: nil), minimum: 1, maximum: 1)))
        }
        // Surrogate escapes are refused, paired or not: a lone one is JSON that strict parsers reject, and a
        // pair is spelled by raw UTF-8 instead.
        for bad in [#"\x"#, #"\u12"#, #"\u12G4"#, #"\"#, #"\U0041"#, #"\ud800"#, #"\uDFFF"#, #"\uD83D\uDE00"#] {
            #expect(!Fixtures.accepts(grammar, "[\"\(bad)\"]"), "\(bad)")
        }
    }

    @Test func `a length bound counts characters, as JSON Schema's maxLength does`() throws {
        let capped = try stringGrammar(maximum: 3)
        #expect(Fixtures.accepts(capped, #"["abc"]"#))
        #expect(!Fixtures.accepts(capped, #"["abcd"]"#))
        #expect(Fixtures.accepts(capped, "[\"é日😀\"]"), "three characters of two, three and four bytes")
        #expect(!Fixtures.accepts(capped, "[\"éé日😀\"]"), "four characters")
        #expect(Fixtures.accepts(capped, #"["\u0041\n\\"]"#), "an escape is one character however it is spelled")
        #expect(!Fixtures.accepts(capped, #"["\u0041\n\\\t"]"#))
        let floored = try stringGrammar(minimum: 2)
        #expect(!Fixtures.accepts(floored, #"["a"]"#))
        #expect(Fixtures.accepts(floored, #"["ab"]"#))
    }

    @Test func `numbers follow RFC 8259, with an exponent that cannot overflow`() throws {
        let grammar = try Fixtures.grammar(.array(.number, minimum: 1, maximum: 1))
        for good in "0 -0 7 -12 0.5 10.25 1e5 1E+5 -2.5e-3 0e0 123456789 1e99 9.9e-99".split(separator: " ") {
            #expect(Fixtures.accepts(grammar, "[\(good)]"), "\(good)")
        }
        // The empty case is spelled by `[]` having no element, which the empty array refuses at `]`.
        for bad in "- 01 00 1. .5 1e 1e+ +1 0x10 1.5.2 --1 1e5e5 1e100 1e-100".split(separator: " ") {
            #expect(!Fixtures.accepts(grammar, "[\(bad)]"), "\(bad)")
        }
    }

    // MARK: Schemas

    /// A schema the grammar must refuse, and a word the refusal must contain so it says why.
    private struct Refusal {
        let what: String
        let schema: String
        let says: String

        init(_ what: String, _ schema: String, says: String) {
            self.what = what
            self.schema = schema
            self.says = says
        }
    }

    @Test func `a schema the grammar cannot honour is refused by naming what it cannot`() {
        let refused: [Refusal] = [
            Refusal(
                "ambiguous union of overlapping first bytes",
                #"{"anyOf":[{"type":"string"},{"enum":["a","b"]}]}"#, says: "ambiguous"),
            Refusal(
                "unknown required property",
                #"{"type":"object","properties":{"a":{"type":"null"}},"required":["a","missing"]}"#,
                says: "required"),
            Refusal("a missing local reference", ##"{"$ref":"#/$defs/missing"}"##, says: "resolve"),
            Refusal(
                "a recursive reference",
                ##"{"$defs":{"node":{"type":"object","properties":{"next":{"$ref":"#/$defs/node"}},"required":["next"]}},"$ref":"#/$defs/node"}"##,
                says: "recursive"),
            Refusal("empty anyOf", #"{"anyOf":[]}"#, says: "anyOf"),
            Refusal("a pattern", #"{"type":"string","pattern":"^a"}"#, says: "pattern"),
            Refusal(
                "unique items", #"{"type":"array","items":{"type":"null"},"uniqueItems":true}"#, says: "uniqueItems"),
            Refusal("multipleOf", #"{"type":"integer","multipleOf":2}"#, says: "multipleOf"),
            Refusal(
                "a numeric bound on a number",
                #"{"type":"object","properties":{"a":{"type":"number","minimum":0}},"required":["a"]}"#, says: "minimum"
            ),
            Refusal("items missing", #"{"type":"array"}"#, says: "items"),
            Refusal("an empty enumeration", #"{"enum":[]}"#, says: "enumeration"),
            Refusal("a non-string enumeration", #"{"enum":[1,2]}"#, says: "strings"),
            Refusal("a duplicate enumeration value", #"{"enum":["a","a"]}"#, says: "duplicate"),
            Refusal("an enumeration value that needs escaping", #"{"enum":["a\nb"]}"#, says: "escape"),
            Refusal(
                "a property that needs escaping",
                #"{"type":"object","properties":{"a\"b":{"type":"null"}},"required":["a\"b"]}"#, says: "escape"),
            Refusal(
                "minItems above maxItems", #"{"type":"array","items":{"type":"null"},"minItems":3,"maxItems":2}"#,
                says: "maxItems"),
            Refusal("minLength above maxLength", #"{"type":"string","minLength":3,"maxLength":2}"#, says: "maxLength"),
            Refusal("an empty integer range", #"{"type":"integer","minimum":5,"maximum":1}"#, says: "integer"),
            Refusal("a top-level integer", #"{"type":"integer","minimum":0,"maximum":9}"#, says: "top-level"),
            Refusal("a top-level number", #"{"type":"number"}"#, says: "top-level"),
            Refusal("text that is not JSON", "{type:", says: "not valid JSON")
        ]
        for refusal in refused {
            do {
                _ = try JSONGrammar(schema: refusal.schema)
                Issue.record("\(refusal.what) was accepted")
            } catch {
                #expect(
                    "\(error)".contains(refusal.says),
                    "\(refusal.what): the refusal does not say why: \(error)")
            }
        }
    }

    @Test func `optional properties, disjoint unions, type arrays, and local $defs/$ref work cleanly`() throws {
        // 1. Optional properties (including leading, middle, and trailing optionals + shared key prefixes!)
        let optSchema = #"""
            {
              "type": "object",
              "properties": {
                "alpha": {"type": "integer", "minimum": 0, "maximum": 9},
                "alt": {"type": "string"},
                "beta": {"type": "boolean"},
                "gamma": {"type": "null"}
              },
              "required": ["beta"]
            }
            """#
        let optGrammar = try JSONGrammar(schema: optSchema, whitespaceRun: 1)
        #expect(Fixtures.accepts(optGrammar, #"{"beta":true}"#))
        #expect(Fixtures.accepts(optGrammar, #"{"alpha":3,"beta":false}"#))
        #expect(Fixtures.accepts(optGrammar, #"{"alt":"hi","beta":true,"gamma":null}"#))
        #expect(Fixtures.accepts(optGrammar, #"{"alpha":1,"alt":"x","beta":true,"gamma":null}"#))
        // Missing required `beta` or out-of-order or trailing comma must be refused!
        #expect(!Fixtures.accepts(optGrammar, #"{}"#))
        #expect(!Fixtures.accepts(optGrammar, #"{"alpha":1}"#))
        #expect(!Fixtures.accepts(optGrammar, #"{"alpha":1,"gamma":null}"#))
        #expect(!Fixtures.accepts(optGrammar, #"{"beta":true,}"#))
        #expect(!Fixtures.accepts(optGrammar, #"{"gamma":null,"beta":true}"#))

        // 2. All-optional object allows `{}` as well as any ordered subset.
        let allOpt = try JSONGrammar(
            schema: #"{"type":"object","properties":{"a":{"type":"null"},"b":{"type":"boolean"}},"required":[]}"#,
            whitespaceRun: 0)
        #expect(Fixtures.accepts(allOpt, #"{}"#))
        #expect(Fixtures.accepts(allOpt, #"{"a":null}"#))
        #expect(Fixtures.accepts(allOpt, #"{"b":false}"#))
        #expect(Fixtures.accepts(allOpt, #"{"a":null,"b":true}"#))
        #expect(!Fixtures.accepts(allOpt, #"{"b":true,"a":null}"#))

        // 3. Type array union `["string", "null"]` + `anyOf` + `oneOf` + `$defs`/`$ref`
        let unionSchema = #"""
            {
              "$defs": {
                "tag": {"type": "object", "properties": {"id": {"type": "integer", "minimum": 1, "maximum": 99}}, "required": ["id"]}
              },
              "type": "object",
              "properties": {
                "label": {"type": ["string", "null"], "maxLength": 8},
                "payload": {"anyOf": [{"$ref": "#/$defs/tag"}, {"type": "array", "items": {"type": "boolean"}, "minItems": 1, "maxItems": 3}, {"type": "null"}]},
                "flag": {"oneOf": [{"type": "boolean"}, {"type": "integer", "minimum": 0, "maximum": 1}]}
              },
              "required": ["label", "payload"]
            }
            """#
        let unionGrammar = try JSONGrammar(schema: unionSchema, whitespaceRun: 0)
        #expect(Fixtures.accepts(unionGrammar, #"{"label":"ok","payload":{"id":7}}"#))
        #expect(Fixtures.accepts(unionGrammar, #"{"label":null,"payload":[true,false],"flag":1}"#))
        #expect(Fixtures.accepts(unionGrammar, #"{"label":"abc","payload":null,"flag":false}"#))
        #expect(!Fixtures.accepts(unionGrammar, #"{"label":123,"payload":null}"#))
        #expect(!Fixtures.accepts(unionGrammar, #"{"label":"123456789","payload":null}"#))
        #expect(!Fixtures.accepts(unionGrammar, #"{"label":null,"payload":{"id":0}}"#))
    }

    @Test func `annotations are ignored and a const is an enumeration of one`() throws {
        let grammar = try JSONGrammar(
            schema: #"""
                {"$schema":"https://json-schema.org/draft/2020-12/schema","title":"call","description":"x",
                 "type":"object","properties":{"kind":{"const":"call","description":"always"},
                 "n":{"type":"integer","exclusiveMinimum":0,"exclusiveMaximum":10,"default":1}},
                 "required":["kind","n"],"additionalProperties":false}
                """#)
        #expect(Fixtures.accepts(grammar, #"{"kind":"call","n":9}"#))
        #expect(!Fixtures.accepts(grammar, #"{"kind":"call","n":10}"#))
        #expect(!Fixtures.accepts(grammar, #"{"kind":"call","n":0}"#))
        #expect(!Fixtures.accepts(grammar, #"{"kind":"other","n":1}"#))
    }

    @Test func `property order follows the document, and whitespace is capped`() throws {
        let grammar = try JSONGrammar(
            schema: #"{"type":"object","properties":{"b":{"type":"null"},"a":{"type":"null"}},"required":["a","b"]}"#,
            whitespaceRun: 1)
        #expect(Fixtures.accepts(grammar, #"{"b":null,"a":null}"#))
        #expect(!Fixtures.accepts(grammar, #"{"a":null,"b":null}"#))
        #expect(
            Fixtures.accepts(grammar, #"{ "b":null }"#.replacingOccurrences(of: "null }", with: #"null, "a":null }"#)))
        #expect(!Fixtures.accepts(grammar, #"{  "b":null,"a":null}"#), "a run of two exceeds the cap of one")
    }

    // MARK: Soundness

    /// **The property that matters.** Mutating a valid document in every way a byte can change, whatever the
    /// grammar still calls complete must be valid by AemiJSON's parser and validator.
    @Test func `nothing the grammar accepts is invalid or off schema`() throws {
        var rng = SeededGenerator(seed: 23)
        let alphabet = Array(#"{}[]",:-+.eE0123456789 tfalsenul\uABCDéx"#.utf8) + [0x80, 0xC3, 0xFF, 0x0A]
        var acceptedMutants = 0
        for (name, shape) in Fixtures.shapes {
            let grammar = try Fixtures.grammar(shape)
            for _ in 0 ..< 600 {
                var bytes = Array(shape.instance(using: &rng, spaced: true).utf8)
                for _ in 0 ..< Int.random(in: 1 ... 3, using: &rng) {
                    let position = Int.random(in: 0 ..< Swift.max(bytes.count, 1), using: &rng)
                    switch Int.random(in: 0 ..< 3, using: &rng) {
                        case 0 where !bytes.isEmpty: bytes[position] = alphabet.randomElement(using: &rng) ?? 0x20
                        case 1 where !bytes.isEmpty: bytes.remove(at: position)
                        default: bytes.insert(alphabet.randomElement(using: &rng) ?? 0x20, at: position)
                    }
                }
                guard Fixtures.accepts(grammar, bytes) else { continue }
                acceptedMutants += 1
                #expect(
                    Fixtures.isValid(bytes, shape),
                    "\(name) accepted a document AemiJSON rejects: \(String(decoding: bytes, as: UTF8.self))")
            }
        }
        #expect(acceptedMutants > 50, "the mutations never produced a document the grammar accepted")
    }

    /// A walk that always takes some allowed byte can never be trapped, and every walk that completes is valid.
    @Test func `there is no dead end, and every walk that completes is valid`() throws {
        var rng = SeededGenerator(seed: 31)
        var completed = 0
        for (name, shape) in Fixtures.shapes {
            let grammar = try Fixtures.grammar(shape)
            for _ in 0 ..< 300 {
                var state = grammar.initialState
                var bytes: [UInt8] = []
                for _ in 0 ..< 400 where !grammar.isComplete(state) {
                    let allowed = (0 ... 255)
                        .compactMap { byte -> (UInt8, JSONGrammar.State)? in
                            grammar.step(state, UInt8(byte)).map { (UInt8(byte), $0) }
                        }
                    #expect(!allowed.isEmpty, "\(name) dead-ended after \(String(decoding: bytes, as: UTF8.self))")
                    guard let (byte, next) = allowed.randomElement(using: &rng) else { break }
                    bytes.append(byte)
                    state = next
                }
                guard grammar.isComplete(state) else { continue }
                completed += 1
                #expect(Fixtures.isValid(bytes, shape), "\(name): \(String(decoding: bytes, as: UTF8.self))")
            }
        }
        #expect(completed > 100, "too few random walks finished to say anything: \(completed)")
    }

    /// The old object automaton and this grammar, asked the same questions about the same bytes, must agree.
    @Test func `the general grammar agrees with the object automaton it generalises`() throws {
        let old = try JSONObjectSchema(integerProperties: ["a", "b"], bounds: -5 ... 20, whitespaceRun: 1)
        let new = try Fixtures.grammar(
            .object([("a", .integer(-5 ... 20)), ("b", .integer(-5 ... 20))]), whitespaceRun: 1)
        var rng = SeededGenerator(seed: 41)
        let alphabet = Array(#"{}":, ab-0123456789"#.utf8)
        for _ in 0 ..< 4000 {
            var bytes = Array(#"{"a":12,"b":-5}"#.utf8)
            for _ in 0 ..< Int.random(in: 0 ... 3, using: &rng) {
                bytes[Int.random(in: 0 ..< bytes.count, using: &rng)] = alphabet.randomElement(using: &rng) ?? 0x20
            }
            var oldState: JSONObjectSchema.State? = old.initialState
            var newState: JSONGrammar.State? = new.initialState
            for (index, byte) in bytes.enumerated() {
                oldState = oldState.flatMap { old.step($0, byte) }
                newState = newState.flatMap { new.step($0, byte) }
                #expect(
                    (oldState == nil) == (newState == nil),
                    "disagree at byte \(index) of \(String(decoding: bytes, as: UTF8.self))")
                guard oldState != nil, newState != nil else { break }
            }
            if let oldState, let newState { #expect(oldState.isComplete == new.isComplete(newState)) }
        }
    }
}
