public import BasaltCore

/// Typed refusal errors for `GBNFGrammar(source:)`.
public enum GBNFGrammarError: Error, Sendable, Equatable {
    case emptyGrammar
    case grammarTooLarge(actual: Int, limit: Int)
    case tooManyRules(limit: Int)
    case missingRootRule
    case undefinedRule(String)
    case syntaxError(line: Int, detail: String)
}

/// Recursive context-free GBNF (llama.cpp Backus-Naur Form) byte grammar implementing `ByteGrammar`.
///
/// Compiles `root ::= ...` rules (including literals, character classes, groups, quantifiers, and recursive rule
/// references) into a normalized production table and tracks a bounded frontier of PDA call stacks (`maxStackDepth`
/// and `maxFrontierSize`), plugging directly into `GrammarConstraint<GBNFGrammar>`.
public struct GBNFGrammar: ByteGrammar, Hashable, Sendable {
    public static let maxSourceBytes = 16_384
    public static let maxRuleCount = 256
    public static let maxStackDepth = 32
    public static let maxFrontierSize = 128

    /// 256-bit byte acceptance mask (`w0..w3` covering bytes `0...255`).
    public struct ByteMask: Hashable, Sendable {
        public let w0: UInt64
        public let w1: UInt64
        public let w2: UInt64
        public let w3: UInt64

        public init(w0: UInt64, w1: UInt64, w2: UInt64, w3: UInt64) {
            (self.w0, self.w1, self.w2, self.w3) = (w0, w1, w2, w3)
        }

        public init(byte: UInt8) {
            self.init(bytes: [byte])
        }

        public init(bytes: [UInt8]) {
            var a: UInt64 = 0
            var b: UInt64 = 0
            var c: UInt64 = 0
            var d: UInt64 = 0
            for byte in bytes {
                let bit: UInt64 = 1 &<< UInt64(byte & 63)
                switch byte >> 6 {
                    case 0: a |= bit
                    case 1: b |= bit
                    case 2: c |= bit
                    default: d |= bit
                }
            }
            (self.w0, self.w1, self.w2, self.w3) = (a, b, c, d)
        }

        @inlinable
        public func contains(_ byte: UInt8) -> Bool {
            let bit: UInt64 = 1 &<< UInt64(byte & 63)
            switch byte >> 6 {
                case 0: return (w0 & bit) != 0
                case 1: return (w1 & bit) != 0
                case 2: return (w2 & bit) != 0
                default: return (w3 & bit) != 0
            }
        }

        public var inverted: ByteMask {
            ByteMask(w0: ~w0, w1: ~w1, w2: ~w2, w3: ~w3)
        }
    }

    enum Element: Hashable, Sendable {
        case byteSet(ByteMask)
        case rule(Int)
    }

    struct Production: Hashable, Sendable {
        let alternatives: [[Element]]
    }

    public struct Frame: Hashable, Sendable {
        let rule: Int
        let alt: Int
        let pos: Int
    }

    public struct State: Hashable, Sendable {
        /// Active PDA stacks at the next byte boundary; an empty stack (`[]`) means `root` has completed.
        let stacks: Set<[Frame]>
    }

    let rootRule: Int
    let productions: [Production]

    public init(source: String) throws(GBNFGrammarError) {
        let bytes = Array(source.utf8)
        guard !bytes.isEmpty else { throw .emptyGrammar }
        guard bytes.count <= Self.maxSourceBytes else {
            throw .grammarTooLarge(actual: bytes.count, limit: Self.maxSourceBytes)
        }
        var parser = GBNFParser(source: source)
        let (root, rules) = try parser.parse()
        self.rootRule = root
        self.productions = rules
    }

    public var initialState: State {
        let seeds: [[Frame]] = productions[rootRule].alternatives.indices
            .map { alt in
                [Frame(rule: rootRule, alt: alt, pos: 0)]
            }
        return State(stacks: epsilonClose(seeds))
    }

    public func step(_ state: State, _ byte: UInt8) -> State? {
        var nextSeeds: [[Frame]] = []
        nextSeeds.reserveCapacity(state.stacks.count)
        for stack in state.stacks {
            guard let top = stack.last else { continue }
            let elements = productions[top.rule].alternatives[top.alt]
            guard top.pos < elements.count,
                case .byteSet(let mask) = elements[top.pos],
                mask.contains(byte)
            else { continue }
            var advanced = stack
            advanced[advanced.count - 1] = Frame(rule: top.rule, alt: top.alt, pos: top.pos + 1)
            nextSeeds.append(advanced)
        }
        guard !nextSeeds.isEmpty else { return nil }
        let closed = epsilonClose(nextSeeds)
        return closed.isEmpty ? nil : State(stacks: closed)
    }

    public func isComplete(_ state: State) -> Bool {
        state.stacks.contains([])
    }

    /// Expands rule calls and completed frames until every active stack is either empty (accepting) or awaiting
    /// a terminal `.byteSet`, guarding against left-recursion loops via a visited set and depth/frontier caps.
    private func epsilonClose(_ seeds: [[Frame]]) -> Set<[Frame]> {
        var visited: Set<[Frame]> = []
        var ready: Set<[Frame]> = []
        var worklist = seeds
        while let current = worklist.popLast() {
            if ready.count >= Self.maxFrontierSize { break }
            guard visited.insert(current).inserted else { continue }
            guard let top = current.last else {
                ready.insert([])
                continue
            }
            let elements = productions[top.rule].alternatives[top.alt]
            if top.pos >= elements.count {
                // Rule finished: pop frame and advance parent caller.
                var popped = current
                popped.removeLast()
                if popped.isEmpty {
                    ready.insert([])
                } else {
                    let parent = popped[popped.count - 1]
                    popped[popped.count - 1] = Frame(rule: parent.rule, alt: parent.alt, pos: parent.pos + 1)
                    worklist.append(popped)
                }
                continue
            }
            switch elements[top.pos] {
                case .byteSet:
                    ready.insert(current)
                case .rule(let callee):
                    guard current.count < Self.maxStackDepth else { continue }
                    // Prevent direct/mutual zero-width left recursion on identical rule call at same position.
                    if current.contains(where: { $0.rule == callee && $0.pos == 0 }) { continue }
                    for alt in productions[callee].alternatives.indices {
                        var pushed = current
                        pushed.append(Frame(rule: callee, alt: alt, pos: 0))
                        worklist.append(pushed)
                    }
            }
        }
        return ready
    }
}
