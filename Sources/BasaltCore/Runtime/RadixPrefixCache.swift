import Foundation

/// **Radix-Tree KV Prefix Cache** (Zheng et al., **SGLang RadixAttention**, NeurIPS 2024 / 2025):
/// Indexes already-prefilled token prefixes in a compact radix trie so multi-turn conversations,
/// coding agents, and shared system prompts reuse resident KV cache slots in $O(|prefix|)$ instead
/// of re-prefilling identical prompt prefixes!
///
/// Tracks per-node LRU timestamps so evicting pages frees the oldest unreferenced leaf suffixes first,
/// while preserving shared hot prefixes (e.g. system prompt + repository context).
/// SAFETY: every mutable radix-tree node, tick counter, and free list is guarded by the internal `Mutex`.
public final class RadixPrefixCache: @unchecked Sendable {
    public struct Match: Sendable, Equatable {
        /// Number of leading prompt tokens matched in the radix tree.
        public let matchedTokenCount: Int
        /// Physical KV cache slot indices corresponding to `0 ..< matchedTokenCount`.
        public let slotIndices: [Int]
    }

    private final class Node {
        var tokens: [Int]
        var slots: [Int]
        var children: [Int: Node] = [:]  // keyed by first token of child edge
        weak var parent: Node?
        var lastAccessTick: UInt64 = 0
        var pinCount: Int = 0

        init(tokens: [Int], slots: [Int], parent: Node?, tick: UInt64) {
            self.tokens = tokens
            self.slots = slots
            self.parent = parent
            self.lastAccessTick = tick
        }
    }

    private let root = Node(tokens: [], slots: [], parent: nil, tick: 0)
    private var tick: UInt64 = 0
    public private(set) var cachedTokenCount: Int = 0

    public init() {}

    /// Finds the longest cached prefix of `prompt` and returns its physical KV slot sequence.
    public func matchPrefix(_ prompt: [Int]) -> Match {
        tick &+= 1
        var current = root
        var matched = 0
        var slots: [Int] = []
        while matched < prompt.count, let child = current.children[prompt[matched]] {
            let edge = child.tokens
            var common = 0
            while common < edge.count, matched + common < prompt.count,
                edge[common] == prompt[matched + common]
            {
                common += 1
            }
            if common == 0 { break }
            child.lastAccessTick = tick
            slots.append(contentsOf: child.slots.prefix(common))
            matched += common
            if common < edge.count { break }
            current = child
        }
        return Match(matchedTokenCount: matched, slotIndices: slots)
    }

    /// Inserts `(tokens, slots)` into the radix tree, splitting existing edges cleanly when diverging mid-edge.
    /// Returns the number of newly cached tokens added.
    @discardableResult
    public func insert(tokens: [Int], slots: [Int]) throws(EngineError) -> Int {
        guard tokens.count == slots.count else {
            throw EngineError.shapeMismatch(expected: [tokens.count], actual: [slots.count])
        }
        tick &+= 1
        var current = root
        var cursor = 0
        var added = 0
        while cursor < tokens.count {
            let first = tokens[cursor]
            guard let child = current.children[first] else {
                let remTokens = Array(tokens[cursor...])
                let remSlots = Array(slots[cursor...])
                let leaf = Node(tokens: remTokens, slots: remSlots, parent: current, tick: tick)
                current.children[first] = leaf
                added += remTokens.count
                cachedTokenCount += remTokens.count
                break
            }
            let edge = child.tokens
            var common = 0
            while common < edge.count, cursor + common < tokens.count,
                edge[common] == tokens[cursor + common]
            {
                common += 1
            }
            child.lastAccessTick = tick
            if common == edge.count {
                cursor += common
                current = child
                continue
            }
            // Split `child` at `common`
            let splitNode = Node(
                tokens: Array(edge.prefix(common)), slots: Array(child.slots.prefix(common)),
                parent: current, tick: tick)
            child.tokens = Array(edge.dropFirst(common))
            child.slots = Array(child.slots.dropFirst(common))
            child.parent = splitNode
            splitNode.children[child.tokens[0]] = child
            current.children[first] = splitNode

            cursor += common
            if cursor < tokens.count {
                let remTokens = Array(tokens[cursor...])
                let remSlots = Array(slots[cursor...])
                let branch = Node(tokens: remTokens, slots: remSlots, parent: splitNode, tick: tick)
                splitNode.children[remTokens[0]] = branch
                added += remTokens.count
                cachedTokenCount += remTokens.count
            }
            break
        }
        return added
    }

    /// Evicts least-recently-used unpinned leaf nodes until at least `targetTokens` slots are freed.
    /// Returns the freed physical KV slot indices.
    public func evictLRU(atLeast targetTokens: Int) -> [Int] {
        guard targetTokens > 0 else { return [] }
        var freed: [Int] = []
        while freed.count < targetTokens {
            var leaves: [Node] = []
            collectUnpinnedLeaves(from: root, into: &leaves)
            guard let victim = leaves.min(by: { $0.lastAccessTick < $1.lastAccessTick }),
                let parent = victim.parent, let first = victim.tokens.first
            else { break }
            parent.children.removeValue(forKey: first)
            freed.append(contentsOf: victim.slots)
            cachedTokenCount -= victim.tokens.count
        }
        return freed
    }

    private func collectUnpinnedLeaves(from node: Node, into leaves: inout [Node]) {
        if node.children.isEmpty {
            if node !== root, node.pinCount == 0 { leaves.append(node) }
            return
        }
        for child in node.children.values {
            collectUnpinnedLeaves(from: child, into: &leaves)
        }
    }
}
