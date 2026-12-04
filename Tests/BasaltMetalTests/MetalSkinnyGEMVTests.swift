import BasaltBackends
import BasaltCore
import Foundation
import Testing

@testable import BasaltMetal

/// Differential numerical verification of every multi-position skinny MMA kernel (`SkinnyGEMV.metal`:
/// `q8_0`, `q4_0`, `q4_K`, `q5_K`, `q6_K`, and `f16`) against `ReferenceBackend` across both eager
/// `MetalBackend.matrixMultiply` and compiled `MetalGraphBackend` regions, including non-tile-aligned
/// output widths (`columns`) and batch sizes `M = 2..8`.
@Suite("Skinny multi-position MMA (SkinnyGEMV)")
struct MetalSkinnyGEMVTests {
    struct Case: CustomTestStringConvertible, Sendable {
        let scheme: QuantisationScheme
        let inner: Int
        let columns: Int
        let batch: Int
        let expectedKernel: String

        var testDescription: String {
            "\(scheme) [\(inner)->\(columns)] M=\(batch) (\(expectedKernel))"
        }
    }

    static let cases: [Case] = [
        Case(scheme: .q8_0, inner: 256, columns: 37, batch: 2, expectedKernel: "skinny_mma_q8_0"),
        Case(scheme: .q8_0, inner: 512, columns: 80, batch: 7, expectedKernel: "skinny_mma_q8_0"),
        Case(scheme: .q4_0, inner: 256, columns: 35, batch: 3, expectedKernel: "skinny_mma_q4_0"),
        Case(scheme: .q4_0, inner: 512, columns: 64, batch: 8, expectedKernel: "skinny_mma_q4_0"),
        Case(scheme: .q4_K, inner: 256, columns: 33, batch: 4, expectedKernel: "skinny_mma_q4_K"),
        Case(scheme: .q4_K, inner: 512, columns: 72, batch: 8, expectedKernel: "skinny_mma_q4_K"),
        Case(scheme: .q5_K, inner: 256, columns: 39, batch: 5, expectedKernel: "skinny_mma_q5_K"),
        Case(scheme: .q5_K, inner: 512, columns: 64, batch: 8, expectedKernel: "skinny_mma_q5_K"),
        Case(scheme: .q6_K, inner: 256, columns: 31, batch: 4, expectedKernel: "skinny_mma_q6_K"),
        Case(scheme: .q6_K, inner: 512, columns: 80, batch: 8, expectedKernel: "skinny_mma_q6_K"),
        Case(scheme: .none(.float16), inner: 256, columns: 41, batch: 4, expectedKernel: "skinny_mma_f16"),
        // Non-32-aligned inner exercises the scalar tail loop in `skinny_mma_f16`.
        Case(scheme: .none(.float16), inner: 77, columns: 29, batch: 6, expectedKernel: "skinny_mma_f16")
    ]

    @Test(arguments: cases)
    func `eager matrixMultiply matches ReferenceBackend within FP16 MMA precision`(_ c: Case) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let weights = try MetalFixtures.tensor(
            shape: [c.inner, c.columns], scheme: c.scheme, seed: UInt64(101 + c.batch), name: "w")
        var input = MutableTensor(
            dataType: .float32, shape: try TensorShape([c.inner, c.batch]))
        let inputValues = GraphFixtures.values(
            count: c.inner * c.batch, seed: UInt64(202 + c.columns), scale: 1.5)
        input.withMutableSpan(of: Float.self) { span in
            for i in inputValues.indices { span[i] = inputValues[i] }
        }
        let req = try MatrixMultiplyRequest(input: try input.view(named: "x"), weights: weights)

        var refOut = MutableTensor(dataType: .float32, shape: req.outputShape)
        try ReferenceBackend().matrixMultiply(req, into: &refOut)
        let expected = try refOut.toFloat32Array()

        var gpuOut = MutableTensor(dataType: .float32, shape: req.outputShape)
        try backend.matrixMultiply(req, into: &gpuOut)
        let produced = try gpuOut.toFloat32Array()

        #expect(produced.count == expected.count)
        let allFinite = produced.allSatisfy(\.isFinite)
        #expect(allFinite)
        let worst = HybridKernelHarness.worstRelativeError(produced, expected)
        #expect(worst < 5e-3, "\(c.testDescription): worst relative error \(worst)")
    }

    @Test(arguments: cases)
    func `compiled graph compiles skinny multi-position projection to SkinnyGEMV and matches oracle`(
        _ c: Case
    ) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let weights = try MetalFixtures.tensor(
            shape: [c.inner, c.columns], scheme: c.scheme, seed: UInt64(303 + c.batch), name: "w")
        let graph = ComputeGraph(
            name: "skinny.\(c.testDescription)",
            inputs: [GraphValue(name: "x", shape: try TensorShape([c.inner, c.batch]), dataType: .float32)],
            outputs: [GraphValue(name: "y", shape: try TensorShape([c.columns, c.batch]), dataType: .float32)],
            constants: ["w": weights],
            nodes: [
                GraphNode(
                    operation: .matmul, inputs: ["x", "w"],
                    output: GraphValue(name: "y", shape: try TensorShape([c.columns, c.batch]), dataType: .float32),
                    attributes: GraphAttributes(transposeRight: true))
            ])

        let compiled = try await backend.compile(graph)
        let region = try #require(compiled as? MetalCompiledGraph)
        let kernels = Set(
            region.program.steps.compactMap { step -> String? in
                guard case .fixed(let k) = step.kernel else { return nil }
                return k.rawValue
            })
        #expect(
            kernels.contains(c.expectedKernel),
            "expected \(c.expectedKernel) in \(kernels) for \(c.testDescription)")

        var input = MutableTensor(
            dataType: .float32, shape: try TensorShape([c.inner, c.batch]))
        let inputValues = GraphFixtures.values(
            count: c.inner * c.batch, seed: UInt64(404 + c.columns), scale: 1.5)
        input.withMutableSpan(of: Float.self) { span in
            for i in inputValues.indices { span[i] = inputValues[i] }
        }
        let view = try input.view(named: "x")

        var refOut = MutableTensor(
            dataType: .float32, shape: try TensorShape([c.columns, c.batch]))
        try ReferenceBackend()
            .matrixMultiply(
                try MatrixMultiplyRequest(input: view, weights: weights), into: &refOut)
        let expected = try refOut.toFloat32Array()

        var outputs = [
            "y": MutableTensor(dataType: .float32, shape: try TensorShape([c.columns, c.batch]))
        ]
        try compiled.execute(inputs: ["x": view], outputs: &outputs, cache: nil)
        let produced = try #require(outputs["y"]).toFloat32Array()

        #expect(produced.count == expected.count)
        let allFinite = produced.allSatisfy(\.isFinite)
        #expect(allFinite)
        let worst = HybridKernelHarness.worstRelativeError(produced, expected)
        #expect(worst < 5e-3, "\(c.testDescription): worst relative error \(worst)")
    }
}
