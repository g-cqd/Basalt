import BasaltCore

/// Who reads each value: `useCount(of:)` counts operand slots (for "is this read exactly once"), `readers(of:)` counts distinct nodes (for "which launches read this") — `add(x, x)` answers differently to each.
struct MetalValueReaders: Sendable {
    private let byValue: [String: [Int]]
    private let slots: [String: Int]
    private let written: [String: Int]

    /// Values the region returns — a reader with no node in the list, which no fold may drop (dropping one would silently omit a returned value).
    let escaping: Set<String>

    init(of graph: ComputeGraph) {
        var byValue: [String: [Int]] = [:]
        var slots: [String: Int] = [:]
        var written: [String: Int] = [:]
        for (index, node) in graph.nodes.enumerated() {
            for operand in node.inputs {
                slots[operand, default: 0] += 1
                if byValue[operand]?.last != index { byValue[operand, default: []].append(index) }
            }
            // First writer wins — the graph is SSA (one writer per name); if that broke, this would silently pick the wrong producer.
            if written[node.output.name] == nil { written[node.output.name] = index }
        }
        self.byValue = byValue
        self.slots = slots
        self.written = written
        self.escaping = Set(graph.outputs.map(\.name))
    }

    func producer(of name: String) -> Int? { written[name] }

    func readers(of name: String) -> [Int] { byValue[name] ?? [] }

    func useCount(of name: String) -> Int {
        (slots[name] ?? 0) + (escaping.contains(name) ? 1 : 0)
    }

    func isPrivate(_ name: String, to inside: some Collection<Int>) -> Bool {
        guard !escaping.contains(name) else { return false }
        return readers(of: name).allSatisfy(inside.contains)
    }
}
