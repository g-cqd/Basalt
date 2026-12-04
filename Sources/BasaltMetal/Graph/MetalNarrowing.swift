import BasaltCore

/// Correctness depends on every reader of a narrowed value being enumerated and being a tiled-GEMM projection; miss one and it silently reads two bytes where it expects four — no crash, just wrong output.
struct MetalNarrowing: Sendable {
    let narrowed: Set<String>

    init(narrowed: Set<String>) { self.narrowed = narrowed }

    init(of graph: ComputeGraph, readers: MetalValueReaders) {
        var narrowed: Set<String> = []
        for node in graph.nodes where Self.canWriteHalf(node) {
            let name = node.output.name
            let consumers = readers.readers(of: name)
            guard !consumers.isEmpty, !readers.escaping.contains(name) else { continue }
            let shape = node.output.shape
            guard
                consumers.allSatisfy({
                    Self.stagesAsHalf(graph.nodes[$0], reading: name, shaped: shape, of: graph)
                })
            else { continue }
            narrowed.insert(name)
        }
        self.narrowed = narrowed
    }

    private static func canWriteHalf(_ node: GraphNode) -> Bool { node.operation == .rmsNorm }

    /// The fp32-weights check matters: an fp32 checkpoint's projection multiplies in fp32 without staging through `half`, so narrowing its operand would be a real precision loss, not a free rounding that already happened.
    private static func stagesAsHalf(
        _ reader: GraphNode, reading name: String, shaped: TensorShape, of graph: ComputeGraph
    ) -> Bool {
        guard reader.operation == .matmul, reader.inputs.count == 2,
            let weights = graph.constants[reader.inputs[1]],
            reader.inputs[0] == name, reader.attributes.transposeRight != false,
            weights.quantisation != .none(.float32),
            !MetalKernel.projectsByTwoPositionGEMV(reader, weights: weights),
            !MetalKernel.projectsBySkinnyMultiGEMV(reader, weights: weights)
        else { return false }
        return shaped.leadingDimension > 0 && shaped.elementCount != shaped.leadingDimension
    }

    func isNarrow(_ name: String) -> Bool { narrowed.contains(name) }

    func element(of name: String) -> TensorDataType {
        narrowed.contains(name) ? .float16 : .float32
    }
}
