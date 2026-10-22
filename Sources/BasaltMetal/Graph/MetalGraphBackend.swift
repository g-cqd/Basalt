public import BasaltCore

import class Foundation.Thread

extension MetalBackend: GraphBackend {
    public var supportedOperations: Set<GraphOperation> {
        [
            .matmul, .rmsNorm, .rope, .attention, .add, .subtract, .multiply, .silu, .gelu, .identity,
            .sigmoid, .convolution, .l2Norm, .deltaRule, .querySplit
        ]
    }

    /// Half the device's working set — `bytesNoCopy` wires pages so they can't be evicted, and the other half must hold activations, cache, and everything else on the machine.
    public var maximumCompiledConstantBytes: Int { context.workingSetBytes / 2 }

    /// Measured per-submission cost on this machine (145–193 µs isolated); the midpoint, since the dispatcher prices with it and a floor would flatter the compiled path.
    public static let submissionSeconds = 0.000_169

    /// Overrides the protocol's default because ``GraphOperation/matmul`` covers both a compiled-weight projection (has a kernel) and an activation-activation contraction (does not).
    public func longestRegion(in graph: ComputeGraph, from start: Int) -> Range<Int> {
        var end = start
        while end < graph.nodes.count {
            let node = graph.nodes[end]
            guard supportedOperations.contains(node.operation) else { break }
            if node.operation == .matmul {
                guard node.inputs.count == 2, graph.constants[node.inputs[1]] != nil else { break }
            }
            end += 1
        }
        return start ..< end
    }

    /// Runs on its own `Thread`, not the cooperative pool: occupying a pool thread for seconds would starve every other task in the process.
    public func compile(_ graph: ComputeGraph) async throws(EngineError) -> any CompiledGraph {
        guard graph.constantByteCount <= maximumCompiledConstantBytes else {
            throw EngineError.allocationTooLarge(
                requested: graph.constantByteCount, limit: maximumCompiledConstantBytes)
        }
        let context = self.context
        let limit = capabilities.maxAllocationBytes
        let resident = maximumCompiledConstantBytes
        let coveredNodes = 0 ..< graph.nodes.count
        let outcome: Result<MetalGraphProgram, EngineError> = await withCheckedContinuation {
            continuation in
            let thread = Thread {
                do throws(EngineError) {
                    continuation.resume(
                        returning: .success(
                            try MetalGraphProgram.build(
                                graph, context: context, allocationLimit: limit,
                                residentLimit: resident)))
                } catch {
                    continuation.resume(returning: .failure(error))
                }
            }
            thread.name = "basalt.metal.compile"
            thread.qualityOfService = .userInitiated
            thread.start()
        }
        return MetalCompiledGraph(
            program: try outcome.get(), context: context, coveredNodes: coveredNodes,
            dispatchOverheadSeconds: Self.submissionSeconds)
    }
}
