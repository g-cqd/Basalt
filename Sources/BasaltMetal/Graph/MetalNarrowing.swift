import BasaltCore

/// Correctness depends on every reader of a narrowed value being enumerated and being a tiled-GEMM projection; miss one and it silently reads two bytes where it expects four — no crash, just wrong output.
struct MetalNarrowing: Sendable {
    private struct GatedCandidate {
        let hostInput: String
        let outputName: String
    }

    let narrowed: Set<String>

    init(narrowed: Set<String>) { self.narrowed = narrowed }

    init(of graph: ComputeGraph, readers: MetalValueReaders, fusion: MetalGraphFusion? = nil) {
        var gatedNormOutputs: Set<String> = []
        var gatedProjectionCandidates: [GatedCandidate] = []
        if let fusion {
            for (hostIndex, action) in fusion.actions.enumerated() {
                guard case .fused(let fold) = action else { continue }
                if fold.kind == .gatedNorm, fold.absorbed.count == 2 {
                    gatedNormOutputs.insert(graph.nodes[fold.absorbed[1]].output.name)
                } else if fold.kind == .gatedProjection, fold.absorbed.count == 2,
                    let candidate = Self.gatedHalfOutputCandidate(
                        host: graph.nodes[hostIndex],
                        multiply: graph.nodes[fold.absorbed[1]],
                        of: graph)
                {
                    gatedProjectionCandidates.append(candidate)
                }
            }
        }
        var narrowed: Set<String> = []
        for node in graph.nodes where Self.canWriteHalf(node, gatedNormOutputs: gatedNormOutputs) {
            if Self.allConsumersStageAsHalf(
                node.output.name, shaped: node.output.shape, readers: readers, of: graph)
            {
                narrowed.insert(node.output.name)
            }
        }
        // Second pass: gated packed GEMM outputs (`silu(gate) * up` -> `ffn_down`) can also write FP16
        // directly when their own input is narrowed to FP16 and every consumer stages activations as half.
        for candidate in gatedProjectionCandidates where narrowed.contains(candidate.hostInput) {
            guard let producerIndex = readers.producer(of: candidate.outputName) else { continue }
            if Self.allConsumersStageAsHalf(
                candidate.outputName, shaped: graph.nodes[producerIndex].output.shape,
                readers: readers, of: graph)
            {
                narrowed.insert(candidate.outputName)
            }
        }
        self.narrowed = narrowed
    }

    private static func gatedHalfOutputCandidate(
        host: GraphNode, multiply: GraphNode, of graph: ComputeGraph
    ) -> GatedCandidate? {
        guard host.inputs.count == 2, let weights = graph.constants[host.inputs[1]] else { return nil }
        let inner = weights.shape.leadingDimension
        let blockAlign: Int =
            switch weights.quantisation {
                case .q4_K, .q5_K, .q6_K: 256
                case .q8_0, .q4_0: 32
                default: 0
            }
        let rows = host.output.shape.elementCount / Swift.max(host.output.shape.leadingDimension, 1)
        let tall = MetalKernel.prefersTallPackedTile(for: weights.quantisation, rows: rows)
        guard blockAlign > 0, inner % blockAlign == 0,
            MetalKernel.readsPackedWeights ?? true,
            MetalKernel.packedGEMM(
                for: weights.quantisation, narrow: true, gated: true, tall: tall,
                narrowOutput: true) != nil
        else { return nil }
        return GatedCandidate(hostInput: host.inputs[0], outputName: multiply.output.name)
    }

    private static func allConsumersStageAsHalf(
        _ name: String, shaped shape: TensorShape, readers: MetalValueReaders, of graph: ComputeGraph
    ) -> Bool {
        let consumers = readers.readers(of: name)
        guard !consumers.isEmpty, !readers.escaping.contains(name) else { return false }
        return consumers.allSatisfy {
            Self.stagesAsHalf(graph.nodes[$0], reading: name, shaped: shape, of: graph)
        }
    }

    private static func canWriteHalf(_ node: GraphNode, gatedNormOutputs: Set<String>) -> Bool {
        node.operation == .rmsNorm || gatedNormOutputs.contains(node.output.name)
    }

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
