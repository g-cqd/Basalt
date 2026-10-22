/// A byte trie over a vocabulary's spellings, so a grammar is stepped once per shared prefix instead of once
/// per token.
///
/// Walking it with a grammar visits only the nodes the grammar still accepts: after `{` expecting a quote, the
/// whole subtree under every other byte is skipped without being looked at, which is where a flat scan over
/// 128,000 spellings spends nearly all its time. Stored as flat arrays (linked child and sibling lists, linked
/// token lists), not nodes with dictionaries, so a 128k vocabulary costs a few megabytes and no per-node
/// allocation.
@usableFromInline
struct TokenTrie: Sendable {
    /// Node 0 is the root; node `n`'s children are `firstChild[n]` and then its `nextSibling` chain.
    @usableFromInline var byteOf: [UInt8] = [0]
    @usableFromInline var firstChild: [Int32] = [-1]
    @usableFromInline var nextSibling: [Int32] = [-1]
    /// The head of the list of tokens whose spelling ends at a node, and each token's successor in it.
    @usableFromInline var terminalHead: [Int32] = [-1]
    @usableFromInline var terminalNext: [Int32]

    /// Empty spellings are skipped: a token with no bytes is never allowed by any constraint.
    init(spellings: [[UInt8]]) {
        terminalNext = [Int32](repeating: -1, count: spellings.count)
        for (token, bytes) in spellings.enumerated() where !bytes.isEmpty {
            var node = 0
            for byte in bytes { node = child(of: node, byte) }
            terminalNext[token] = terminalHead[node]
            terminalHead[node] = Int32(token)
        }
    }

    var nodeCount: Int { byteOf.count }

    private mutating func child(of node: Int, _ byte: UInt8) -> Int {
        var existing = firstChild[node]
        while existing >= 0 {
            if byteOf[Int(existing)] == byte { return Int(existing) }
            existing = nextSibling[Int(existing)]
        }
        let created = byteOf.count
        byteOf.append(byte)
        firstChild.append(-1)
        nextSibling.append(firstChild[node])
        terminalHead.append(-1)
        firstChild[node] = Int32(created)
        return created
    }

    /// Every token whose whole spelling `grammar` accepts from `state`, ascending.
    ///
    /// `@inlinable` on purpose, and it is the difference between this being fast and being 50 times slower: the
    /// walk is generic over the grammar and the grammar lives in another module, so without it every step and
    /// every state copy goes through unspecialized witness tables. Inlined, the module that knows the concrete
    /// grammar compiles the walk for it.
    @inlinable
    func allowedTokens<Grammar: ByteGrammar>(
        from state: Grammar.State, under grammar: Grammar
    ) -> [Int32] {
        var allowed: [Int32] = []
        var pending: [(node: Int32, state: Grammar.State)] = [(0, state)]
        while let (node, here) = pending.popLast() {
            var child = firstChild[Int(node)]
            while child >= 0 {
                if let next = grammar.step(here, byteOf[Int(child)]) {
                    var token = terminalHead[Int(child)]
                    while token >= 0 {
                        allowed.append(token)
                        token = terminalNext[Int(token)]
                    }
                    if firstChild[Int(child)] >= 0 { pending.append((child, next)) }
                }
                child = nextSibling[Int(child)]
            }
        }
        allowed.sort()
        return allowed
    }
}
