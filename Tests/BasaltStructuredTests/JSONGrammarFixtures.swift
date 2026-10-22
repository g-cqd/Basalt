import AemiJSON
import BasaltCore
import Foundation

@testable import BasaltStructured

/// Shared by the grammar's suites. Everything about what is valid JSON, and what conforms to a schema, is
/// AemiJSON's decision: its strict RFC 8259 parser and its JSON Schema validator are the oracle, and this
/// file contains no second opinion about either.
enum JSONGrammarFixtures {
    /// A shape that renders as a JSON Schema document and as a random instance of itself. The only thing the
    /// tests invent; the schema text is what both the grammar and AemiJSON's validator then read.
    indirect enum Shape: Sendable {
        case object([(String, Shape)])
        case array(Shape, minimum: Int, maximum: Int?)
        case string(minimum: Int, maximum: Int?)
        case enumeration([String])
        case integer(ClosedRange<Int>)
        case number
        case boolean
        case null

        var schema: String {
            switch self {
                case .object(let properties):
                    let body = properties.map { "\"\($0.0)\":\($0.1.schema)" }.joined(separator: ",")
                    let names = properties.map { "\"\($0.0)\"" }.joined(separator: ",")
                    return "{\"type\":\"object\",\"properties\":{\(body)},\"required\":[\(names)]}"
                case .array(let item, let minimum, let maximum):
                    let upper = maximum.map { ",\"maxItems\":\($0)" } ?? ""
                    return "{\"type\":\"array\",\"items\":\(item.schema),\"minItems\":\(minimum)\(upper)}"
                case .string(let minimum, let maximum):
                    let upper = maximum.map { ",\"maxLength\":\($0)" } ?? ""
                    return "{\"type\":\"string\",\"minLength\":\(minimum)\(upper)}"
                case .enumeration(let values):
                    return "{\"enum\":[\(values.map { "\"\($0)\"" }.joined(separator: ","))]}"
                case .integer(let range):
                    return "{\"type\":\"integer\",\"minimum\":\(range.lowerBound),\"maximum\":\(range.upperBound)}"
                case .number: return "{\"type\":\"number\"}"
                case .boolean: return "{\"type\":\"boolean\"}"
                case .null: return "{\"type\":\"null\"}"
            }
        }

        func instance(using rng: inout SeededGenerator, spaced: Bool) -> String {
            func gap(_ rng: inout SeededGenerator) -> String {
                spaced && Int.random(in: 0 ..< 3, using: &rng) == 0 ? " " : ""
            }
            switch self {
                case .object(let properties):
                    let body = properties.map { name, shape -> String in
                        let value = shape.instance(using: &rng, spaced: spaced)
                        return "\(gap(&rng))\"\(name)\"\(gap(&rng)):\(gap(&rng))\(value)\(gap(&rng))"
                    }
                    return "{" + body.joined(separator: ",") + "}"
                case .array(let item, let minimum, let maximum):
                    let count = Int.random(in: minimum ... Swift.min(maximum ?? minimum + 3, minimum + 3), using: &rng)
                    let parts = (0 ..< count)
                        .map { _ in
                            gap(&rng) + item.instance(using: &rng, spaced: spaced) + gap(&rng)
                        }
                    return "[" + parts.joined(separator: ",") + "]"
                case .string(let minimum, let maximum):
                    let length = Int.random(in: minimum ... Swift.min(maximum ?? minimum + 6, minimum + 6), using: &rng)
                    let pool = Array("abcXYZ019 -_é日😀")
                    return "\"" + String((0 ..< length).compactMap { _ in pool.randomElement(using: &rng) }) + "\""
                case .enumeration(let values):
                    return "\"" + (values.randomElement(using: &rng) ?? "") + "\""
                case .integer(let range): return String(Int.random(in: range, using: &rng))
                case .number:
                    return ["0", "-1", "3.25", "1e3", "-0.5E-2", "12", "0.0", "1e99"].randomElement(using: &rng) ?? "0"
                case .boolean: return Bool.random(using: &rng) ? "true" : "false"
                case .null: return "null"
            }
        }
    }

    static let everything = Shape.object([
        ("name", .string(minimum: 0, maximum: 12)), ("age", .integer(0 ... 120)),
        ("kind", .enumeration(["cat", "dog", "bird"])), ("ok", .boolean), ("score", .number),
        ("tags", .array(.string(minimum: 1, maximum: 6), minimum: 1, maximum: 3)), ("nothing", .null),
        ("inner", .object([("x", .integer(-9 ... 9)), ("y", .boolean)]))
    ])

    static let toolCall = Shape.object([
        ("tool", .enumeration(["search", "read", "write"])),
        ("arguments", .object([("query", .string(minimum: 0, maximum: nil)), ("limit", .integer(1 ... 50))]))
    ])

    static let list = Shape.array(.integer(0 ... 99), minimum: 0, maximum: 4)

    static let shapes: [(name: String, shape: Shape)] = [
        ("everything", everything), ("tool call", toolCall), ("list", list)
    ]

    static func grammar(_ shape: Shape, whitespaceRun: Int = 2) throws -> JSONGrammar {
        try JSONGrammar(schema: shape.schema, whitespaceRun: whitespaceRun)
    }

    /// The state after every byte, or `nil` at the first byte the grammar refuses.
    static func run(_ grammar: JSONGrammar, _ bytes: [UInt8]) -> JSONGrammar.State? {
        var state = grammar.initialState
        for byte in bytes {
            guard let next = grammar.step(state, byte) else { return nil }
            state = next
        }
        return state
    }

    static func accepts(_ grammar: JSONGrammar, _ text: String) -> Bool {
        accepts(grammar, Array(text.utf8))
    }

    static func accepts(_ grammar: JSONGrammar, _ bytes: [UInt8]) -> Bool {
        run(grammar, bytes).map(grammar.isComplete) ?? false
    }

    /// Whether AemiJSON parses `bytes` strictly and its validator finds them valid for `shape`.
    static func isValid(_ bytes: [UInt8], _ shape: Shape) -> Bool {
        guard let schema = try? JSONSchema(parsing: shape.schema),
            let document = try? AemiJSON.parse(bytes)
        else { return false }
        return schema.validate(document.root).isValid
    }
}
