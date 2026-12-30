import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltMetal

@Suite("MPS Prefill GEMM & Shared Activation Pool")
struct MetalMPSPrefillTests {
    @Test
    func `dequantise_q6_K_blk_f16 + MPSMatrixMultiplication matches packed GEMM for plain and gated projections`()
        async throws
    {
        guard let backend = MetalFixtures.backend() else { return }
        let inner = 512
        let columns = 128
        let tokens = 64
        let gateW = try MetalFixtures.tensor(
            shape: [inner, columns], scheme: .q6_K, seed: 41, name: "w_gate")
        let upW = try MetalFixtures.tensor(
            shape: [inner, columns], scheme: .q6_K, seed: 42, name: "w_up")
        let gain = try MetalFixtures.tensor(
            shape: [inner], scheme: .none(.float32), seed: 43, name: "gain")
        let xDesc = GraphValue(name: "x", shape: try TensorShape([inner, tokens]), dataType: .float32)
        let nDesc = GraphValue(name: "n", shape: try TensorShape([inner, tokens]), dataType: .float32)
        let gDesc = GraphValue(name: "g", shape: try TensorShape([columns, tokens]), dataType: .float32)
        let sDesc = GraphValue(name: "s", shape: try TensorShape([columns, tokens]), dataType: .float32)
        let uDesc = GraphValue(name: "u", shape: try TensorShape([columns, tokens]), dataType: .float32)
        let yDesc = GraphValue(name: "y", shape: try TensorShape([columns, tokens]), dataType: .float32)
        let graph = ComputeGraph(
            name: "mps.prefill.gated",
            inputs: [xDesc],
            outputs: [yDesc],
            constants: ["w_gate": gateW, "w_up": upW, "gain": gain],
            nodes: [
                GraphNode(
                    operation: .rmsNorm, inputs: ["x", "gain"], output: nDesc,
                    attributes: GraphAttributes(epsilon: 1e-6)),
                GraphNode(
                    operation: .matmul, inputs: ["n", "w_gate"], output: gDesc,
                    attributes: GraphAttributes(transposeRight: true)),
                GraphNode(operation: .silu, inputs: ["g"], output: sDesc),
                GraphNode(
                    operation: .matmul, inputs: ["n", "w_up"], output: uDesc,
                    attributes: GraphAttributes(transposeRight: true)),
                GraphNode(operation: .multiply, inputs: ["s", "u"], output: yDesc)
            ])
        try graph.validate()

        let inputValues = GraphFixtures.values(count: inner * tokens, seed: 44, scale: 1.5)
        var inputTensor = MutableTensor(dataType: .float32, shape: xDesc.shape)
        inputTensor.withMutableSpan(of: Float.self) { span in
            for idx in inputValues.indices { span[idx] = inputValues[idx] }
        }
        let view = try inputTensor.view(named: "x")

        let mpsCompiled = try await MetalKernel.$mpsPrefillMinimumRows.withValue(32) {
            try await backend.compile(graph)
        }
        let packedCompiled = try await MetalKernel.$mpsPrefillMinimumRows.withValue(nil) {
            try await MetalKernel.$readsPackedWeights.withValue(true) {
                try await backend.compile(graph)
            }
        }
        let mpsRegion = try #require(mpsCompiled as? MetalCompiledGraph)
        let hasMPS = mpsRegion.program.steps.contains {
            if case .mpsMatMul = $0.kernel { return true }
            return false
        }
        #expect(hasMPS, "expected inline MPSMatrixMultiplication step for rows=64 >= 32")
        #expect(mpsRegion.program.sharesActivationPool)

        var mpsOut = ["y": MutableTensor(dataType: .float32, shape: yDesc.shape)]
        var packedOut = ["y": MutableTensor(dataType: .float32, shape: yDesc.shape)]
        try mpsCompiled.execute(inputs: ["x": view], outputs: &mpsOut, cache: nil)
        try packedCompiled.execute(inputs: ["x": view], outputs: &packedOut, cache: nil)

        let a = try #require(mpsOut["y"]).toFloat32Array()
        let b = try #require(packedOut["y"]).toFloat32Array()
        let worst = HybridKernelHarness.worstRelativeError(a, b)
        #expect(worst < 1e-3, "MPS prefill vs packed GEMM worst relative error \(worst)")
    }
}
