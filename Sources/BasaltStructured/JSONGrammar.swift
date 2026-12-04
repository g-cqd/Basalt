import AemiJSONCore
public import BasaltCore

/// A pushdown automaton for the documents a JSON Schema describes, one byte at a time.
///
/// The schema is compiled once into a table of nodes; a state is then a stack of open containers, a mode, and a
/// run of whitespace, all values, so testing a byte is a copy and a discard and a mask can be cached by state.
/// Whitespace runs are capped, because an unbounded run is a way for a sampler to never finish.
///
/// Supports:
/// - Objects with required **and optional** properties (ordered canonically; skipping optional properties
///   selects deterministically from the prefix-free remaining candidates up to the next required property)
/// - Arrays (`minItems`, `maxItems`), strings (`minLength`, `maxLength`), bounded integers, RFC 8259 numbers,
///   booleans, null, string `enum` / `const`
/// - First-byte-disjoint unions via `anyOf`, `oneOf`, or type arrays (e.g. `["string", "null"]`)
/// - Non-recursive local `$defs` / `definitions` with `$ref` (`#/$defs/...`, `#/definitions/...`)
public struct JSONGrammar: ByteGrammar, Hashable {
    public let whitespaceRun: Int

    let nodes: [Node]

    let root: Int

    enum Node: Sendable, Hashable {
        /// Each key as its quoted bytes, whether it is required, and the node of each value.
        case object(keys: [[UInt8]], required: [Bool], children: [Int])
        case array(item: Int, minimum: Int, maximum: Int)
        case string(minimum: Int, maximum: Int)
        /// A prefix-free set of byte strings, sorted, each the whole text of one value.
        case literal([[UInt8]])
        case integer(BoundedInteger)
        case number
        /// A disjoint union of child nodes routed deterministically by their first non-whitespace byte.
        case union([Int])
    }

    /// `schema` is a JSON Schema document, as UTF-8 text.
    public init(schema: String, whitespaceRun: Int = 4) throws(EngineError) {
        try self.init(schema: Array(schema.utf8), whitespaceRun: whitespaceRun)
    }

    public init(schema bytes: [UInt8], whitespaceRun: Int = 4) throws(EngineError) {
        let document: JSONDocument
        do {
            document = try AemiJSON.parse(bytes)
        } catch {
            throw EngineError.malformedField("the schema is not valid JSON: \(error)")
        }
        var compiler = Compiler(documentRoot: document.root)
        let root = try compiler.compile(document.root, at: "")
        if compiler.canBeTopLevelNumber(root) {
            throw EngineError.malformedField(
                "a top-level number cannot say where it ends: after `1` the next byte could be `2`. "
                    + "Wrap it in an object or an array")
        }
        self.nodes = compiler.nodes
        self.root = root
        self.whitespaceRun = Swift.max(whitespaceRun, 0)
    }

    /// A value type: what the grammar has read, and what it expects next.
    public struct State: Sendable, Hashable {
        var stack: [Frame] = []
        var mode: Mode
        var whitespace = 0
    }

    enum Frame: Sendable, Hashable {
        /// `index` is the active property being read (or the earliest candidate property before a key).
        case object(node: Int, index: Int)
        /// `count` is the elements begun so far.
        case array(node: Int, count: Int)
    }

    enum Mode: Sendable, Hashable {
        case value(Int)
        /// Expecting a property key (or `}` if `canClose` is true — when all remaining properties are optional).
        case beforeKey(canClose: Bool)
        /// Reading a single disambiguated key at `offset` (for `stack.last` `.object(node, index)`).
        case key(offset: Int)
        /// Reading an ambiguous prefix of one of the candidate keys in `[start ... end]` at `offset`.
        case keyMatch(start: Int, end: Int, offset: Int)
        case afterKey
        case arrayStart
        case literal(node: Int, low: Int, high: Int, offset: Int)
        case string(StringState)
        case integer(node: Int, progress: BoundedInteger.Progress)
        case number(phase: NumberPhase, digits: Int)
        case afterValue
        case done
    }

    public var initialState: State { State(mode: .value(root)) }

    public func isComplete(_ state: State) -> Bool { state.mode == .done }

    public func jsonStringBodyRemainingCharacters(_ state: State) -> Int? {
        guard case .string(let s) = state.mode, s.phase == .body else { return nil }
        if s.maximum == Int.max { return Int.max }
        return Swift.max(0, s.maximum - s.length)
    }

    public func step(_ state: State, _ byte: UInt8) -> State? {
        if Self.isWhitespace(byte), allowsWhitespace(state.mode) {
            guard state.whitespace < whitespaceRun else { return nil }
            var next = state
            next.whitespace += 1
            return next
        }
        var next = state
        next.whitespace = 0
        switch state.mode {
            case .value(let node): return startValue(node, byte, next)
            case .beforeKey(let canClose): return beforeKey(canClose: canClose, byte, next)
            case .key(let offset): return keyByte(offset, byte, next)
            case .keyMatch(let start, let end, let offset):
                return keyMatchByte(start: start, end: end, offset: offset, byte, next)
            case .afterKey: return afterKey(byte, next)
            case .arrayStart: return arrayStart(byte, next)
            case .literal(let node, let low, let high, let offset):
                return literalByte(node, low: low, high: high, offset: offset, byte, next)
            case .string(let string): return stringByte(string, byte, next)
            case .integer(let node, let progress): return integerByte(node, progress, byte, next)
            case .number(let phase, let digits): return numberByte(phase, digits, byte, next)
            case .afterValue: return afterValue(byte, next)
            case .done: return nil
        }
    }

    private func allowsWhitespace(_ mode: Mode) -> Bool {
        switch mode {
            case .value, .beforeKey, .afterKey, .arrayStart, .afterValue: true
            default: false
        }
    }

    static func isWhitespace(_ byte: UInt8) -> Bool {
        byte == 0x20 || byte == 0x09 || byte == 0x0A || byte == 0x0D
    }

    /// The first byte of a value of `node`.
    func startValue(_ node: Int, _ byte: UInt8, _ next: State) -> State? {
        var next = next
        switch nodes[node] {
            case .object(let keys, let required, _):
                guard byte == UInt8(ascii: "{") else { return nil }
                next.stack.append(.object(node: node, index: 0))
                let canClose = keys.isEmpty || !required.contains(true)
                next.mode = .beforeKey(canClose: canClose)
                return next
            case .array:
                guard byte == UInt8(ascii: "[") else { return nil }
                next.stack.append(.array(node: node, count: 0))
                next.mode = .arrayStart
                return next
            case .string(let minimum, let maximum):
                guard byte == UInt8(ascii: "\"") else { return nil }
                next.mode = .string(StringState(minimum: minimum, maximum: maximum))
                return next
            case .literal(let alternatives):
                return literalByte(
                    node, low: 0, high: alternatives.count - 1, offset: 0, byte, next)
            case .integer(let integer):
                guard let progress = integer.start(byte) else { return nil }
                next.mode = .integer(node: node, progress: progress)
                return next
            case .number:
                guard let phase = NumberPhase.start(byte) else { return nil }
                next.mode = .number(phase: phase, digits: 1)
                return next
            case .union(let branches):
                // Compiler guarantees branches have pairwise-disjoint first bytes, so at most one matches.
                for branch in branches {
                    if let matched = startValue(branch, byte, next) { return matched }
                }
                return nil
        }
    }

    /// A value has just ended: back to the container around it, or finished.
    func completed(_ state: State) -> State {
        var next = state
        next.mode = next.stack.isEmpty ? .done : .afterValue
        return next
    }

    /// Closes the innermost container.
    func closed(_ state: State) -> State {
        var next = state
        next.stack.removeLast()
        return completed(next)
    }
}
