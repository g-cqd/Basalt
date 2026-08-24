import BasaltCore

import class Foundation.Thread

/// The GPU as a *compiling* backend, which is the level at which it is worth
/// driving at decode.
///
/// **The measurement that forced this.** `MetalContext.dispatch` does
/// `commit(); waitUntilCompleted()` per operation, and an isolated probe with a
/// trivial kernel put that round trip at 145–193 µs against 2–6 µs for the buffer
/// creation the same call performs. A decode step issues 211 matmuls, so the
/// three submission strategies price out as:
///
/// | strategy | per token |
/// |---|---|
/// | one commit per operation | 25.9 ms |
/// | grouped per layer | 5.16 ms |
/// | one command buffer per token | 0.47 ms |
///
/// against a weights roof of ~1.55 ms for this model and llama.cpp's entire
/// budget of ~6 ms. No routing decision, kernel tuning or backend choice reaches
/// that: it is the shape of the contract, and the only thing that changes it is
/// who decides when to submit.
///
/// **Two corollaries from the same profile, both of which reversed earlier
/// plans.** Fusing attention into a kernel does not pay off on its own — 30
/// layers × 145–193 µs is 4.4–5.8 ms of *new* floor against the ~8 ms a
/// vectorised host reduction costs — and wins only inside a single per-token
/// submission. And the "four extra round trips per layer" objection that kept
/// `rmsNorm`, `softmax`, `rope` and `activation` off this backend was correct for
/// separate dispatches and does not apply to encoders inside one buffer.
extension MetalBackend: GraphBackend {
    /// What a decode step is made of, and nothing else.
    ///
    /// Deliberately not every ``GraphOperation``. The planner reads this set to
    /// decide what to hand over, so claiming an operation with no kernel behind
    /// it would make it offer a region this backend then has to refuse — and a
    /// refusal after planning is a split that could have been avoided.
    /// ``GraphOperation/softmax`` in particular is absent as a *standalone* node
    /// even though attention performs one, because a row-wise softmax over an
    /// arbitrary value is a different kernel from the online one fused into the
    /// reduction, and this backend does not ship it.
    public var supportedOperations: Set<GraphOperation> {
        [.matmul, .rmsNorm, .rope, .attention, .add, .subtract, .multiply, .silu, .gelu, .identity]
    }

    /// Weight bytes one region may hold resident.
    ///
    /// Half the device's working set, which is ``WeightBufferCache``'s own
    /// budget and for the same reason: `bytesNoCopy` makes pages resident *and
    /// wired*, wired pages cannot be evicted, and the other half has to hold the
    /// activations, the cache, and everything on the machine that is not this
    /// backend.
    public var maximumCompiledConstantBytes: Int { context.workingSetBytes / 2 }

    /// Measured cost of one submission, independent of shape.
    ///
    /// 145–193 µs on this machine, taken with an isolated device and a kernel
    /// that adds one to one float — so the spread is background load, not work.
    /// The midpoint is used because the dispatcher prices with it and a floor
    /// would flatter the compiled path against alternatives measured the same
    /// way.
    public static let submissionSeconds = 0.000_169

    /// The longest run from `start` this backend could take as one region.
    ///
    /// Overrides the protocol's default, which checks only the operation set.
    /// That is not enough here: ``GraphOperation/matmul`` covers both a
    /// projection against compiled-in weights and a contraction of two
    /// activations, and only the first has a kernel. Stopping at the second in
    /// the *planner* rather than at compile is what turns a refused region into
    /// a split one.
    ///
    /// - Complexity: O(*nodes*).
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
        return start..<end
    }

    /// Resolves a region into device buffers and encodable steps.
    ///
    /// There is no model compiler here and no toolchain — every pipeline was
    /// built at probe time — so what this costs is *wiring*: `bytesNoCopy` makes
    /// each weight tensor's pages resident and wired at a measured ~21 µs per
    /// MiB. That is about two seconds for a 105 MB checkpoint, and it is not new
    /// work: the per-operation path pays exactly the same total, spread over the
    /// first token that touches each tensor.
    ///
    /// It runs on a thread of its own rather than on the cooperative pool for
    /// the reason ``ANEGraphBackend/compile(_:)`` gives: occupying a pool thread
    /// for seconds starves every other task in the process.
    ///
    /// - Throws: ``EngineError/unsupportedOperation(backend:operation:)`` naming
    ///   the node that could not be lowered, which the planner reads as a request
    ///   to split.
    /// - Complexity: O(*nodes*) plus one page-table walk per weight tensor.
    ///   Called at load, never inside a token.
    public func compile(_ graph: ComputeGraph) async throws(EngineError) -> any CompiledGraph {
        guard graph.constantByteCount <= maximumCompiledConstantBytes else {
            throw EngineError.allocationTooLarge(
                requested: graph.constantByteCount, limit: maximumCompiledConstantBytes)
        }
        let context = self.context
        let limit = capabilities.maxAllocationBytes
        let resident = maximumCompiledConstantBytes
        let coveredNodes = 0..<graph.nodes.count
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
