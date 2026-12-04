import AemiJSONCore
import BasaltCore

extension JSONGrammar {
    /// Reads a JSON Schema document into the node table, children before parents.
    ///
    /// The document is parsed by AemiJSON, so what counts as JSON is its strict RFC 8259 reader's decision and
    /// not this file's. What this file decides is which schema keywords it can honour byte by byte, and it
    /// refuses every other one by name: a keyword silently ignored is a document the schema forbids that the
    /// sampler is still allowed to write.
    struct Compiler {
        var nodes: [Node] = []

        /// Keywords that describe a schema and constrain nothing.
        private static let annotations = words(
            "$schema $id $comment title description default examples deprecated readOnly writeOnly format")

        /// Every keyword each kind of schema may carry besides annotations: the whole of what is supported, in one
        /// place. Anything else is refused by name.
        /// Note: `x-order` is Apple `FoundationModels.GenerationSchema`'s property-ordering hint and is honoured
        /// directly in `object(_:at:)`.
        private static let supported: [String: Set<String>] = [
            "enumeration": words("type enum const"),
            "object": words("type properties required additionalProperties x-order"),
            "array": words("type items minItems maxItems uniqueItems"),
            "string": words("type minLength maxLength"),
            "integer": words("type minimum maximum exclusiveMinimum exclusiveMaximum"),
            "number": words("type"), "boolean": words("type"), "null": words("type")
        ]

        private static func words(_ text: String) -> Set<String> {
            Set(text.split(separator: " ").map(String.init))
        }

        mutating func compile(_ schema: JSON, at path: String) throws(EngineError) -> Int {
            guard schema.isObject else {
                throw Self.refusal(path, "a schema must be an object")
            }
            let members = Self.members(of: schema)
            if schema["enum"].exists || schema["const"].exists {
                try Self.check(members, kind: "enumeration", at: path)
                return try enumeration(schema, at: path)
            }
            guard schema["type"].exists else {
                throw Self.refusal(path, "no `type`, so nothing says what to generate")
            }
            guard let type = schema["type"].string else {
                throw Self.refusal(path, "`type` must be one string; a union of types is not supported")
            }
            try Self.check(members, kind: type, at: path)
            switch type {
                case "object": return try object(schema, at: path)
                case "array": return try array(schema, at: path)
                case "string": return try string(schema, at: path)
                case "integer": return try integer(schema, at: path)
                case "number": return add(.number)
                case "boolean": return add(.literal([Array("false".utf8), Array("true".utf8)]))
                default: return add(.literal([Array("null".utf8)]))
            }
        }

        private mutating func add(_ node: Node) -> Int {
            nodes.append(node)
            return nodes.count - 1
        }

        private mutating func object(_ schema: JSON, at path: String) throws(EngineError) -> Int {
            let properties = Self.members(of: schema["properties"])
            let names = properties.map(\.0)
            guard Set(names).count == names.count else {
                throw Self.refusal(path, "duplicate property in \(names)")
            }
            let required = schema["required"].arrayValue.compactMap(\.string)
            guard Set(required) == Set(names) else {
                throw Self.refusal(
                    path,
                    "every property must be required: an optional property would make the keys that "
                        + "follow it ambiguous. Properties \(names), required \(required)")
            }
            let orderedProperties: [(String, JSON)]
            if schema["x-order"].isArray {
                let order = schema["x-order"].arrayValue.compactMap(\.string)
                guard Set(order) == Set(names), order.count == names.count else {
                    throw Self.refusal(
                        path,
                        "`x-order` \(order) must name every property once (\(names))")
                }
                let byName = Dictionary(uniqueKeysWithValues: properties)
                orderedProperties = order.compactMap { name in byName[name].map { (name, $0) } }
            } else {
                orderedProperties = properties
            }
            var keys: [[UInt8]] = []
            var children: [Int] = []
            for (name, property) in orderedProperties {
                keys.append(try Self.quoted(name, what: "property", at: path))
                children.append(try compile(property, at: path + "/properties/" + name))
            }
            return add(.object(keys: keys, children: children))
        }

        private mutating func array(_ schema: JSON, at path: String) throws(EngineError) -> Int {
            if schema["uniqueItems"].bool == true {
                throw Self.refusal(path, "`uniqueItems: true` cannot be enforced one byte at a time")
            }
            guard schema["items"].isObject else {
                throw Self.refusal(path, "`items` must be a schema, or the elements are unconstrained")
            }
            let (minimum, maximum) = try Self.range(schema, "minItems", "maxItems", at: path)
            let item = try compile(schema["items"], at: path + "/items")
            return add(.array(item: item, minimum: minimum, maximum: maximum))
        }

        private mutating func string(_ schema: JSON, at path: String) throws(EngineError) -> Int {
            let (minimum, maximum) = try Self.range(schema, "minLength", "maxLength", at: path)
            return add(.string(minimum: minimum, maximum: maximum))
        }

        private mutating func integer(_ schema: JSON, at path: String) throws(EngineError) -> Int {
            var low = try Self.whole(schema, "minimum", default: Int.min, at: path)
            var high = try Self.whole(schema, "maximum", default: Int.max, at: path)
            // An exclusive bound one step inside, saturating so a bound at the edge of `Int` cannot overflow.
            low = Swift.max(
                low, try Self.whole(schema, "exclusiveMinimum", default: Int.min, at: path).addingSaturating(1))
            high = Swift.min(
                high, try Self.whole(schema, "exclusiveMaximum", default: Int.max, at: path).addingSaturating(-1))
            guard low <= high else { throw Self.refusal(path, "no integer lies in \(low)...\(high)") }
            return add(.integer(BoundedInteger(bounds: low ... high)))
        }

        private mutating func enumeration(_ schema: JSON, at path: String) throws(EngineError) -> Int {
            var values: [String] = []
            if schema["const"].exists {
                guard let value = schema["const"].string else {
                    throw Self.refusal(path, "`const` must be a string; other values are not supported")
                }
                values = [value]
            } else {
                for element in schema["enum"].arrayValue {
                    guard let value = element.string else {
                        throw Self.refusal(path, "`enum` may hold only strings")
                    }
                    values.append(value)
                }
            }
            guard !values.isEmpty else { throw Self.refusal(path, "an enumeration needs a value") }
            guard Set(values).count == values.count else {
                throw Self.refusal(path, "duplicate value in \(values)")
            }
            var alternatives = try values.map { (value: String) throws(EngineError) -> [UInt8] in
                try Self.quoted(value, what: "enumeration value", at: path)
            }
            alternatives.sort { $0.lexicographicallyPrecedes($1) }
            return add(.literal(alternatives))
        }

        // MARK: Reading

        private static func members(of schema: JSON) -> [(String, JSON)] {
            var members: [(String, JSON)] = []
            schema.forEachMember { members.append(($0, $1)) }
            return members
        }

        /// Refuses a keyword `kind` of schema does not support, or a `kind` that is not a JSON Schema type at all.
        private static func check(
            _ members: [(String, JSON)], kind: String, at path: String
        ) throws(EngineError) {
            guard let allowed = supported[kind] else {
                throw refusal(path, "type \"\(kind)\" is not a JSON Schema type")
            }
            for (keyword, _) in members where !allowed.contains(keyword) && !annotations.contains(keyword) {
                throw refusal(
                    path,
                    "keyword `\(keyword)` is not supported by constrained decoding. Ignoring it would let "
                        + "the sampler write a document this schema forbids")
            }
        }

        /// An integer keyword, or `fallback` when absent.
        private static func whole(
            _ schema: JSON, _ keyword: String, default fallback: Int, at path: String
        ) throws(EngineError) -> Int {
            let value = schema[keyword]
            guard value.exists else { return fallback }
            guard let number = value.int else { throw refusal(path, "`\(keyword)` must be an integer here") }
            return number
        }

        /// A `(minimum, maximum)` pair of non-negative counts, the maximum defaulting to unbounded.
        private static func range(
            _ schema: JSON, _ low: String, _ high: String, at path: String
        ) throws(EngineError) -> (Int, Int) {
            let minimum = try whole(schema, low, default: 0, at: path)
            let maximum = try whole(schema, high, default: Int.max, at: path)
            guard minimum >= 0, maximum >= 0 else { throw refusal(path, "`\(low)` and `\(high)` may not be negative") }
            guard maximum >= minimum else { throw refusal(path, "\(low) \(minimum) exceeds \(high) \(maximum)") }
            return (minimum, maximum)
        }

        /// `"text"` as bytes, refusing anything JSON would have to escape: the automaton matches it byte for byte.
        static func quoted(_ text: String, what: String, at path: String) throws(EngineError) -> [UInt8] {
            let bytes = Array(text.utf8)
            if what == "property", bytes.isEmpty {
                throw refusal(path, "a property name may not be empty")
            }
            guard bytes.allSatisfy({ $0 >= 0x20 && $0 != 0x22 && $0 != 0x5C }) else {
                throw refusal(path, "\(what) \"\(text)\" holds a byte JSON would have to escape")
            }
            return [0x22] + bytes + [0x22]
        }

        static func refusal(_ path: String, _ detail: String) -> EngineError {
            EngineError.malformedField("schema \(path.isEmpty ? "#" : path): \(detail)")
        }
    }
}

extension Int {
    /// `self + delta`, clamped to `Int`'s range instead of trapping.
    fileprivate func addingSaturating(_ delta: Int) -> Int {
        let (sum, overflow) = addingReportingOverflow(delta)
        return overflow ? (delta > 0 ? Int.max : Int.min) : sum
    }
}
