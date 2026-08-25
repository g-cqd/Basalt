import BasaltCore

/// Who reads each value a region produces, and whether the region hands it back.
///
/// **Every question a fusion asks is a question about readers, and until now each
/// one was asked with a counter built at the site that asked it.** That was
/// enough while the only rule was "exactly one", which is what
/// ``MetalGraphFusion`` could express: a pair of adjacent nodes, the first
/// feeding the second and nobody else. The folds that are left are not that
/// shape. A gated feed-forward's multiply is three nodes from the projection it
/// belongs to; a normalisation's output is read by two or three projections at
/// once and is *still* foldable, because what would be folded into them does not
/// remove it. Both need the reader set, not its size.
///
/// So the analysis is one object, built once per compilation, and the two
/// pre-passes that consult it — ``MetalGraphFusion`` and ``MetalNarrowing`` —
/// ask it rather than each rebuilding a dictionary from `graph.nodes`.
///
/// ### Two counts, deliberately, and they are not the same number
///
/// ``useCount(of:)`` counts *operand slots*, so a node that names one value twice
/// counts twice, and a value the region returns counts once more. That is the
/// quantity a fold that means to *delete* a value needs: it asks "is this read
/// exactly once, by the node absorbing it", and `add(x, x)` must not answer yes.
///
/// ``readers(of:)`` counts *nodes*, deduplicated and in graph order. That is the
/// quantity a fold that means to *keep* a value needs — "which launches will read
/// this, and are they all inside the fold" — and for that question `add(x, x)` is
/// one launch.
struct MetalValueReaders: Sendable {
    /// Node indices naming each value as an operand, ascending and without
    /// repeats.
    private let byValue: [String: [Int]]

    /// Operand slots naming each value, repeats included.
    private let slots: [String: Int]

    /// The node that writes each value.
    ///
    /// Here rather than in a table of its own because it answers the *other*
    /// half of the same question, and a fold that moves a node needs both: a
    /// launch that computes a node early has to know that what that node reads
    /// was written earlier still. See
    /// ``MetalGraphFusion/gatedProjectionFold(at:of:readers:spoken:)``.
    private let written: [String: Int]

    /// Values the region returns to its caller.
    ///
    /// A reader the node list does not contain, and the one that no fold may
    /// argue away: the boundary stages these out by name after the last dispatch
    /// drains.
    let escaping: Set<String>

    /// Indexes `graph`.
    ///
    /// - Complexity: O(*nodes* · *operands*).
    init(of graph: ComputeGraph) {
        var byValue: [String: [Int]] = [:]
        var slots: [String: Int] = [:]
        var written: [String: Int] = [:]
        for (index, node) in graph.nodes.enumerated() {
            for operand in node.inputs {
                slots[operand, default: 0] += 1
                if byValue[operand]?.last != index { byValue[operand, default: []].append(index) }
            }
            // First writer wins. The graph is in SSA form, so there is only one;
            // a lowering that broke that would otherwise have the later node
            // silently decide where a fold may stand.
            if written[node.output.name] == nil { written[node.output.name] = index }
        }
        self.byValue = byValue
        self.slots = slots
        self.written = written
        self.escaping = Set(graph.outputs.map(\.name))
    }

    /// The node that writes `name`, or `nil` for a constant or a region input.
    ///
    /// - Complexity: O(1).
    func producer(of name: String) -> Int? { written[name] }

    /// Nodes that read `name`, ascending.
    ///
    /// - Complexity: O(1).
    func readers(of name: String) -> [Int] { byValue[name] ?? [] }

    /// Operand slots naming `name`, plus one if the region hands it back.
    ///
    /// - Complexity: O(1).
    func useCount(of name: String) -> Int {
        (slots[name] ?? 0) + (escaping.contains(name) ? 1 : 0)
    }

    /// Whether `name` is read only by nodes in `inside`, and never handed back.
    ///
    /// The test a fold makes before it deletes a value: everything that would
    /// have read it is inside the launch that no longer writes it.
    ///
    /// - Complexity: O(*readers*).
    func isPrivate(_ name: String, to inside: some Collection<Int>) -> Bool {
        guard !escaping.contains(name) else { return false }
        return readers(of: name).allSatisfy(inside.contains)
    }
}
