/// **Token-Tree Speculative Verification** (Miao et al., SpecInfer 2024; Cai et al., Medusa 2024;
/// Li et al., **EAGLE-3**, arXiv:2503.01840, 2025; **Grammar-Guided Tree Speculation**, 2026).
///
/// On Apple Silicon single-request decode, GPU forward passes are 100% DRAM-bandwidth bound:
/// evaluating a 16-node draft tree costs nearly the exact same wall-clock time as evaluating 1 token.
/// `DraftTokenTree` represents a branching tree of candidate token continuations (from GaaD multi-branch
/// grammar enums/keys, SuffixDecoding multi-match continuations, or an EAGLE-3 / Medusa head), flattens
/// it in topological order with explicit `parent` indices and per-node causal ancestry masks, and verifies
/// the longest exact greedy-matching root-to-leaf path in **one** batched target verification pass!
public struct DraftTokenTree: Sendable, Equatable {
    public struct Node: Sendable, Equatable {
        /// Proposed token identifier at this node (`-1` for the synthetic root anchor representing the last committed token).
        public let token: Int
        /// Parent index in `nodes`, or `-1` for the root (index 0).
        public let parent: Int
        /// Depth from root (`0` for root, `1` for direct continuations, etc.).
        public let depth: Int

        public init(token: Int, parent: Int, depth: Int) {
            self.token = token
            self.parent = parent
            self.depth = depth
        }
    }

    /// Topologically ordered nodes (`nodes[0]` is always the root anchor with `parent == -1, depth == 0`).
    public private(set) var nodes: [Node]

    public init(rootToken: Int) {
        self.nodes = [Node(token: rootToken, parent: -1, depth: 0)]
    }

    /// Appends a child token under `parentIndex` and returns the new node's index.
    @discardableResult
    public mutating func addChild(token: Int, parent parentIndex: Int) -> Int {
        precondition(parentIndex >= 0 && parentIndex < nodes.count)
        let childIdx = nodes.count
        nodes.append(
            Node(token: token, parent: parentIndex, depth: nodes[parentIndex].depth + 1))
        return childIdx
    }

    /// Relative position offsets from the root token's position (`[0, 1, 1, 2, ...]`).
    public func relativePositions(basePosition: Int) -> [Int] {
        nodes.map { basePosition + $0.depth }
    }

    /// Returns the `[nodeCount][nodeCount]` boolean tree-attention mask:
    /// `mask[q][k] == true` iff node `k` is an ancestor of node `q` (including `k == q`).
    public func ancestorAttentionMask() -> [[Bool]] {
        let n = nodes.count
        var mask = Array(repeating: Array(repeating: false, count: n), count: n)
        for q in 0 ..< n {
            var cur = q
            while cur >= 0 {
                mask[q][cur] = true
                cur = nodes[cur].parent
            }
        }
        return mask
    }

    /// Given the target model's greedy next-token predictions `predictedNext[i]` for every tree node `i`
    /// (`predictedNext.count == nodes.count`), walks from the root down the exact matching child chain
    /// and returns:
    /// - `acceptedTokens`: the exact sequence of accepted tokens including the final bonus/correction token;
    /// - `acceptedNodePath`: the tree indices (`0`, followed by each matched child) whose KV entries should be kept!
    ///
    /// Guarantees **bit-exact** equivalence with plain autoregressive greedy decoding.
    public func verifyGreedy(
        predictedNext: [Int]
    ) -> (acceptedTokens: [Int], acceptedNodePath: [Int]) {
        guard predictedNext.count == nodes.count, !nodes.isEmpty else {
            return ([], [])
        }
        // Build adjacency list from parent -> children
        var children = Array(repeating: [Int](), count: nodes.count)
        for idx in 1 ..< nodes.count {
            children[nodes[idx].parent].append(idx)
        }
        var path: [Int] = [0]
        var accepted: [Int] = []
        var cursor = 0
        while true {
            let targetPick = predictedNext[cursor]
            guard let match = children[cursor].first(where: { nodes[$0].token == targetPick }) else {
                // Target picked a token not proposed as a child: emit it as the exact bonus/correction token!
                accepted.append(targetPick)
                break
            }
            accepted.append(targetPick)
            path.append(match)
            cursor = match
        }
        return (accepted, path)
    }

    /// Builds a multi-branch draft tree directly from a `GrammarConstraint` (Grammar-Guided Tree Speculation!):
    /// explores up to `maxNodes` states (branching when out-degree is `1 ..< maxBranching`, e.g. JSON enums
    /// or optional object keys) without mutating `constraint`.
    public static func fromGrammar<Grammar: ByteGrammar>(
        rootToken: Int,
        constraint: GrammarConstraint<Grammar>,
        maxNodes: Int = 16,
        maxDepth: Int = 6,
        maxBranching: Int = 4
    ) -> DraftTokenTree {
        var tree = DraftTokenTree(rootToken: rootToken)
        guard maxNodes > 1, maxDepth > 0 else { return tree }
        var queue: [(nodeIdx: Int, state: GrammarConstraint<Grammar>)] = [(0, constraint)]
        var head = 0
        while head < queue.count, tree.nodes.count < maxNodes {
            let (parentIdx, current) = queue[head]
            head += 1
            if current.isComplete || tree.nodes[parentIdx].depth >= maxDepth { continue }
            guard let mask = current.cachedMask() else { continue }
            guard !mask.allowed.isEmpty, mask.allowed.count <= maxBranching else { continue }
            for tok in mask.allowed {
                if tree.nodes.count >= maxNodes { break }
                var next = current
                guard (try? next.advance(to: Int(tok))) != nil else { continue }
                let childIdx = tree.addChild(token: Int(tok), parent: parentIdx)
                queue.append((childIdx, next))
            }
        }
        return tree
    }
}
