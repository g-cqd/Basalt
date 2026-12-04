import BasaltCore
import Metal

/// Compiled Metal lowering for sparse Mixture-of-Experts graph nodes and per-row scalar multiply:
/// - ``GraphOperation/moeRouter`` -> `moe_route_topk` (softmax + top-K + optional `per_expert_scale`)
/// - ``GraphOperation/moeGatherMatmul`` -> `gather_mm_*` (single batched GPU dispatch over `[K, N, E]`)
/// - ``GraphOperation/moeCombine`` -> `moe_combine` (weighted sum across active experts)
extension MetalGraphBuilder {
    mutating func emitMoE(_ node: GraphNode) throws(EngineError) {
        switch node.operation {
            case .moeRouter: try emitMoERouter(node)
            case .moeGatherMatmul: try emitMoEGatherMatmul(node)
            case .moeCombine: try emitMoECombine(node)
            default: throw refusal("unexpected MoE operation \(node.operation.rawValue)")
        }
    }

    mutating func emitElementwiseScalarBroadcast(
        _ node: GraphNode,
        left: MetalGraphStep.Binding,
        rhsName: String,
        count: Int,
        rowLength: Int
    ) throws(EngineError) {
        let grid = MTLSize(
            width: count.dividedRoundingUp(by: Self.threadsPerThreadgroup), height: 1, depth: 1)
        let params = ElementwiseParams(
            count: UInt32(count), mode: ElementwiseParams.Mode.multiplyPerRowScalar.rawValue,
            rowLength: UInt32(rowLength))
        try appendMoEStep(
            kernel: .elementwise, bindings: [left, try binding(of: rhsName).at(1)],
            writing: node.output, payload: .elementwise(params), grid: grid)
    }

    private mutating func emitMoERouter(_ node: GraphNode) throws(EngineError) {
        guard (1 ... 2).contains(node.inputs.count),
            let topK = node.attributes.topK, (1 ... 16).contains(topK)
        else {
            throw refusal("moeRouter \(node.output.name) requires 1..2 inputs and 1 <= topK <= 16")
        }
        let logitsShape = try shape(of: node.inputs[0])
        let experts = logitsShape.leadingDimension
        guard experts >= topK else {
            throw EngineError.shapeMismatch(expected: [topK], actual: [experts])
        }
        let tokens = logitsShape.elementCount / experts
        let logits = try binding(of: node.inputs[0]).at(0)
        var scale = logits.at(1)
        var hasScale: UInt32 = 0
        if node.inputs.count == 2 {
            let scaleView = try requireConstant(node.inputs[1], for: node.output.name, expected: experts)
            scale = MetalGraphStep.Binding(.buffer(try materialise(scaleView)), at: 1)
            hasScale = 1
        }
        let params = MoERouterParams(
            expertCount: UInt32(experts), topK: UInt32(topK),
            tokens: UInt32(tokens), hasScale: hasScale)
        try appendMoEStep(
            kernel: .moeRouteTopK, bindings: [logits, scale], writing: node.output,
            payload: .moeRouter(params), grid: MTLSize(width: tokens, height: 1, depth: 1))
    }

    private mutating func emitMoEGatherMatmul(_ node: GraphNode) throws(EngineError) {
        guard node.inputs.count == 3, let weights = constants[node.inputs[1]],
            let topK = node.attributes.topK, topK > 0
        else {
            throw refusal(
                "moeGatherMatmul \(node.output.name) requires (input, constant weights, route) and topK > 0"
            )
        }
        let dims = weights.shape.dimensions
        guard dims.count == 3 else { throw EngineError.invalidShape(dimensions: dims) }
        let (innerCols, outRows) = (dims[0], dims[1])
        let outPairs = node.output.shape.elementCount / Swift.max(outRows, 1)
        guard outRows > 0, outPairs > 0, outPairs % topK == 0 else {
            throw EngineError.shapeMismatch(
                expected: [outRows, topK], actual: node.output.shape.dimensions)
        }
        let (kernel, rowStride) = try MetalBackend.gatherKernel(
            quantisation: weights.quantisation, innerCols: innerCols)
        let wrapped = try wrap(weights)
        let params = GatherMMParams(
            tokens: UInt32(outPairs / topK), topK: UInt32(topK), outRows: UInt32(outRows),
            innerCols: UInt32(innerCols), expertStride: UInt64(rowStride * outRows),
            rowStride: UInt64(rowStride),
            inputStride: (node.attributes.inputIsPerPair ?? false) ? UInt32(topK) : 1,
            weightOffset: UInt32(wrapped.offset), routeStride: UInt32(2 * topK))
        let grid = MTLSize(width: (outRows + 3) / 4, height: outPairs, depth: 1)
        let wBind = MetalGraphStep.Binding(.buffer(wrapped.buffer), at: 0)
        let inputs = [wBind, try binding(of: node.inputs[0]).at(1), try binding(of: node.inputs[2]).at(2)]
        try appendMoEStep(
            kernel: kernel, bindings: inputs, writing: node.output,
            payload: .moeGatherMM(params), grid: grid)
    }

    private mutating func emitMoECombine(_ node: GraphNode) throws(EngineError) {
        guard node.inputs.count == 2, let topK = node.attributes.topK, topK > 0 else {
            throw refusal("moeCombine \(node.output.name) requires (expertOutputs, route) and topK > 0")
        }
        let hidden = node.output.shape.leadingDimension
        guard hidden > 0, node.output.shape.elementCount % hidden == 0 else {
            throw EngineError.invalidShape(dimensions: node.output.shape.dimensions)
        }
        let tokens = node.output.shape.elementCount / hidden
        let params = MoECombineParams(
            hidden: UInt32(hidden), topK: UInt32(topK), tokens: UInt32(tokens))
        let grid = MTLSize(
            width: hidden.dividedRoundingUp(by: Self.threadsPerThreadgroup),
            height: tokens, depth: 1)
        let inputs = [try binding(of: node.inputs[0]).at(0), try binding(of: node.inputs[1]).at(1)]
        try appendMoEStep(
            kernel: .moeCombine, bindings: inputs, writing: node.output,
            payload: .moeCombine(params), grid: grid)
    }

    private func requireConstant(
        _ name: String, for nodeName: String, expected count: Int
    ) throws(EngineError) -> TensorView {
        guard let view = constants[name] else {
            throw refusal("\(nodeName): \(name) must be a constant")
        }
        guard view.elementCount == count else {
            throw EngineError.shapeMismatch(expected: [count], actual: [view.elementCount])
        }
        return view
    }

    private mutating func appendMoEStep(
        kernel: MetalKernel,
        bindings: [MetalGraphStep.Binding],
        writing outputValue: GraphValue,
        payload: MetalGraphStep.Payload,
        grid: MTLSize
    ) throws(EngineError) {
        let output = try activation(outputValue)
        let outIdx = bindings.count
        steps.append(
            MetalGraphStep(
                kernel: .fixed(kernel),
                bindings: bindings + [MetalGraphStep.Binding(.buffer(output), at: outIdx)],
                payload: payload,
                payloadIndex: outIdx + 1,
                threadgroups: grid,
                writes: [.buffer(output)]))
    }
}
