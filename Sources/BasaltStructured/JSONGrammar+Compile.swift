import AemiJSONCore
import BasaltCore

extension JSONGrammar {
    /// Reads a JSON Schema document into the node table, children before parents.
    ///
    /// Supports objects (with required and optional properties, `x-order`), arrays, strings, bounded
    /// integers, numbers, booleans, null, `enum`/`const`, first-byte-disjoint `anyOf`/`oneOf`/type-array
    /// unions, and non-recursive local `$defs`/`definitions` with `$ref`.
    struct Compiler {
        let documentRoot: JSON
        var nodes: [Node] = []
        private var activeRefs: Set<String> = []
        private var compiledRefs: [String: Int] = [:]

        /// Keywords that describe a schema and constrain nothing.
        private static let annotations = words(
            "$schema $id $comment title description default examples deprecated readOnly writeOnly format $defs definitions"
        )

        /// Every keyword each kind of schema may carry besides annotations.
        private static let supported: [String: Set<String>] = [
            "enumeration": words("type enum const"),
            "object": words("type properties required additionalProperties x-order"),
            "array": words("type items minItems maxItems uniqueItems"),
            "string": words("type minLength maxLength"),
            "integer": words("type minimum maximum exclusiveMinimum exclusiveMaximum"),
            "number": words("type"), "boolean": words("type"), "null": words("type"),
            "union": words("anyOf oneOf"),
            "ref": words("$ref")
        ]

        private static func words(_ text: String) -> Set<String> {
            Set(text.split(separator: " ").map(String.init))
        }

        mutating func compile(_ schema: JSON, at path: String) throws(EngineError) -> Int {
            guard schema.isObject else {
                throw Self.refusal(path, "a schema must be an object")
            }
            let members = Self.members(of: schema)
            if schema["$ref"].exists {
                try Self.check(members, kind: "ref", at: path)
                return try compileRef(schema, at: path)
            }
            if schema["anyOf"].exists || schema["oneOf"].exists {
                try Self.check(members, kind: "union", at: path)
                return try compileUnion(schema, at: path)
            }
            if schema["enum"].exists || schema["const"].exists {
                try Self.check(members, kind: "enumeration", at: path)
                return try enumeration(schema, at: path)
            }
            guard schema["type"].exists else {
                throw Self.refusal(path, "no `type`, so nothing says what to generate")
            }
            if schema["type"].isArray {
                return try compileTypeArray(schema, members: members, at: path)
            }
            guard let type = schema["type"].string else {
                throw Self.refusal(path, "`type` must be a string or array of strings")
            }
            try Self.check(members, kind: type, at: path)
            return try compileSingleType(type, schema: schema, at: path)
        }

        private mutating func compileSingleType(
            _ type: String, schema: JSON, at path: String
        ) throws(EngineError) -> Int {
            switch type {
                case "object": return try object(schema, at: path)
                case "array": return try array(schema, at: path)
                case "string": return try string(schema, at: path)
                case "integer": return try integer(schema, at: path)
                case "number": return add(.number)
                case "boolean": return add(.literal([Array("false".utf8), Array("true".utf8)]))
                case "null": return add(.literal([Array("null".utf8)]))
                default: throw Self.refusal(path, "type \"\(type)\" is not a JSON Schema type")
            }
        }

        /// Resolves local JSON Pointer `#/$defs/<name>` or `#/definitions/<name>`, refusing cycles.
        private mutating func compileRef(_ schema: JSON, at path: String) throws(EngineError) -> Int {
            guard let ref = schema["$ref"].string else {
                throw Self.refusal(path, "`$ref` must be a JSON Pointer string")
            }
            if let cached = compiledRefs[ref] { return cached }
            guard activeRefs.insert(ref).inserted else {
                throw Self.refusal(path, "recursive `$ref` \"\(ref)\" is not supported")
            }
            defer { activeRefs.remove(ref) }
            guard ref.hasPrefix("#/") else {
                throw Self.refusal(path, "only local `#/...` `$ref` pointers are supported (got \"\(ref)\")")
            }
            let segments = ref.dropFirst(2).split(separator: "/").map { Self.unescapePointerSegment($0) }
            var target = documentRoot
            for segment in segments {
                target = target[segment]
                guard target.exists else {
                    throw Self.refusal(path, "`$ref` \"\(ref)\" does not resolve in this schema")
                }
            }
            let node = try compile(target, at: ref)
            compiledRefs[ref] = node
            return node
        }

        /// Compiles `anyOf` or `oneOf` into a first-byte-disjoint `.union` node (or single branch if count == 1).
        private mutating func compileUnion(_ schema: JSON, at path: String) throws(EngineError) -> Int {
            let keyword = schema["anyOf"].exists ? "anyOf" : "oneOf"
            let rawBranches = schema[keyword].arrayValue
            guard !rawBranches.isEmpty else {
                throw Self.refusal(path, "`\(keyword)` must list at least one branch")
            }
            var compiled: [Int] = []
            for (index, branch) in rawBranches.enumerated() {
                compiled.append(try compile(branch, at: "\(path)/\(keyword)/\(index)"))
            }
            return try buildDisjointUnion(compiled, keyword: keyword, at: path)
        }

        /// Compiles a JSON Schema type array such as `{"type": ["string", "null"], "maxLength": 10}`.
        private mutating func compileTypeArray(
            _ schema: JSON, members: [(String, JSON)], at path: String
        ) throws(EngineError) -> Int {
            let types = schema["type"].arrayValue.compactMap(\.string)
            guard !types.isEmpty, types.count == schema["type"].arrayValue.count else {
                throw Self.refusal(path, "`type` array must contain only type name strings")
            }
            guard Set(types).count == types.count else {
                throw Self.refusal(path, "duplicate type in `type` union \(types)")
            }
            // Validate every keyword is allowed by at least one member type in the union.
            let unionAllowed = types.reduce(into: Set<String>()) { acc, type in
                if let set = Self.supported[type] { acc.formUnion(set) }
            }
            for type in types where Self.supported[type] == nil {
                throw Self.refusal(path, "type \"\(type)\" is not a JSON Schema type")
            }
            for (keyword, _) in members
            where !unionAllowed.contains(keyword) && !Self.annotations.contains(keyword) {
                throw Self.refusal(
                    path,
                    "keyword `\(keyword)` is not supported by constrained decoding. Ignoring it would let "
                        + "the sampler write a document this schema forbids")
            }
            var compiled: [Int] = []
            for type in types {
                compiled.append(try compileSingleType(type, schema: schema, at: path))
            }
            return try buildDisjointUnion(compiled, keyword: "type", at: path)
        }

        private mutating func buildDisjointUnion(
            _ branches: [Int], keyword: String, at path: String
        ) throws(EngineError) -> Int {
            // Flatten nested unions so first-byte checking sees every concrete alternative.
            var flat: [Int] = []
            for branch in branches {
                if case .union(let nested) = nodes[branch] {
                    flat.append(contentsOf: nested)
                } else {
                    flat.append(branch)
                }
            }
            if flat.count == 1 { return flat[0] }
            var claimedBytes = Set<UInt8>()
            for branch in flat {
                let firsts = firstBytes(of: branch)
                let overlap = claimedBytes.intersection(firsts)
                if !overlap.isEmpty {
                    let sample = overlap.sorted().first.map { String(UnicodeScalar($0)) } ?? "?"
                    throw Self.refusal(
                        path,
                        "`\(keyword)` union has ambiguous branches sharing first byte `\(sample)`")
                }
                claimedBytes.formUnion(firsts)
            }
            return add(.union(flat))
        }

        func firstBytes(of node: Int) -> Set<UInt8> {
            switch nodes[node] {
                case .object: [UInt8(ascii: "{")]
                case .array: [UInt8(ascii: "[")]
                case .string: [UInt8(ascii: "\"")]
                case .literal(let alts): Set(alts.compactMap(\.first))
                case .integer(let bounded):
                    Set((0 ... 255).compactMap { bounded.start(UInt8($0)) != nil ? UInt8($0) : nil })
                case .number:
                    Set([UInt8(ascii: "-")] + (UInt8(ascii: "0") ... UInt8(ascii: "9")))
                case .union(let branches):
                    branches.reduce(into: Set<UInt8>()) { $0.formUnion(firstBytes(of: $1)) }
            }
        }

        func canBeTopLevelNumber(_ node: Int) -> Bool {
            switch nodes[node] {
                case .integer, .number: true
                case .union(let branches): branches.contains { canBeTopLevelNumber($0) }
                default: false
            }
        }

        private mutating func add(_ node: Node) -> Int {
            nodes.append(node)
            return nodes.count - 1
        }
    }
}

extension JSONGrammar.Compiler {
    private mutating func object(_ schema: JSON, at path: String) throws(EngineError) -> Int {
        let properties = Self.members(of: schema["properties"])
        let names = properties.map(\.0)
        guard Set(names).count == names.count else {
            throw Self.refusal(path, "duplicate property in \(names)")
        }
        let requiredList = schema["required"].arrayValue.compactMap(\.string)
        let requiredSet = Set(requiredList)
        let unknownRequired = requiredSet.subtracting(names)
        guard unknownRequired.isEmpty else {
            throw Self.refusal(
                path,
                "`required` names properties not in `properties`: \(unknownRequired.sorted())")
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
        var requiredFlags: [Bool] = []
        var children: [Int] = []
        for (name, property) in orderedProperties {
            keys.append(try Self.quoted(name, what: "property", at: path))
            requiredFlags.append(requiredSet.contains(name))
            children.append(try compile(property, at: path + "/properties/" + name))
        }
        return add(.object(keys: keys, required: requiredFlags, children: children))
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

    private static func unescapePointerSegment(_ segment: Substring) -> String {
        var out = ""
        out.reserveCapacity(segment.count)
        var idx = segment.startIndex
        while idx < segment.endIndex {
            let ch = segment[idx]
            let next = segment.index(after: idx)
            if ch == "~", next < segment.endIndex {
                if segment[next] == "1" {
                    out.append("/")
                    idx = segment.index(after: next)
                    continue
                }
                if segment[next] == "0" {
                    out.append("~")
                    idx = segment.index(after: next)
                    continue
                }
            }
            out.append(ch)
            idx = next
        }
        return out
    }

    private static func members(of schema: JSON) -> [(String, JSON)] {
        var members: [(String, JSON)] = []
        schema.forEachMember { members.append(($0, $1)) }
        return members
    }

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

    private static func whole(
        _ schema: JSON, _ keyword: String, default fallback: Int, at path: String
    ) throws(EngineError) -> Int {
        let value = schema[keyword]
        guard value.exists else { return fallback }
        guard let number = value.int else { throw refusal(path, "`\(keyword)` must be an integer here") }
        return number
    }

    private static func range(
        _ schema: JSON, _ low: String, _ high: String, at path: String
    ) throws(EngineError) -> (Int, Int) {
        let minimum = try whole(schema, low, default: 0, at: path)
        let maximum = try whole(schema, high, default: Int.max, at: path)
        guard minimum >= 0, maximum >= 0 else { throw refusal(path, "`\(low)` and `\(high)` may not be negative") }
        guard maximum >= minimum else { throw refusal(path, "\(low) \(minimum) exceeds \(high) \(maximum)") }
        return (minimum, maximum)
    }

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

extension Int {
    /// `self + delta`, clamped to `Int`'s range instead of trapping.
    fileprivate func addingSaturating(_ delta: Int) -> Int {
        let (sum, overflow) = addingReportingOverflow(delta)
        return overflow ? (delta > 0 ? Int.max : Int.min) : sum
    }
}
