import BasaltCore
import Foundation
import Testing

@testable import BasaltMetal

/// What the compiler does with a recurrent node the kernels cannot compute, handed to it directly as a `ComputeGraph`.
///
/// `LinearAttentionGeometry` accepts any positive tap count and key width, and a graph reaches the compiler without
/// passing through the lowering that checks them. A ninth tap would lose the newest input; a key row of 516 would be
/// silently cut at 512 lanes' worth; one of 1 or 3 elements holds no whole float4. Each is refused by name.
@Suite("Hybrid nodes at the compiler boundary")
struct MetalHybridBoundaryTests {
    private func geometry(width: Int = 4, keyDimension: Int = 8) throws -> LinearAttentionGeometry {
        try LinearAttentionGeometry(
            convolutionWidth: width, keyHeadCount: 1, valueHeadCount: 2, keyHeadDimension: keyDimension,
            valueHeadDimension: 4, valueHeadOrder: .tiled)
    }

    private func value(_ name: String, _ elements: Int) throws -> GraphValue {
        GraphValue(name: name, shape: try TensorShape([elements, 1]), dataType: .float32)
    }

    private func constant(_ name: String, _ elements: Int) throws -> TensorView {
        try MetalFixtures.tensor(shape: [elements], scheme: .none(.float32), seed: 3, name: name)
    }

    /// One graph per operation, each a single node over a well-formed operand set, so that the only thing wrong with
    /// it is the geometry.
    private func graph(_ operation: GraphOperation, _ geometry: LinearAttentionGeometry) throws -> ComputeGraph {
        let channels = geometry.convolutionChannels
        let state = GraphAttributes(
            epsilon: 1e-6, scale: 0.5, recurrentSlot: 0, linearGeometry: geometry)
        switch operation {
            case .convolution:
                return ComputeGraph(
                    name: "boundary.convolution", inputs: [try value("x", channels)],
                    outputs: [try value("y", channels)],
                    constants: ["taps": try constant("taps", channels * geometry.convolutionWidth)],
                    nodes: [
                        GraphNode(
                            operation: .convolution, inputs: ["x", "taps"],
                            output: try value("y", channels), attributes: state)
                    ])
            case .l2Norm:
                return ComputeGraph(
                    name: "boundary.l2", inputs: [try value("x", channels)],
                    outputs: [try value("y", 2 * geometry.keyWidth)],
                    nodes: [
                        GraphNode(
                            operation: .l2Norm, inputs: ["x"],
                            output: try value("y", 2 * geometry.keyWidth), attributes: state)
                    ])
            default:
                let heads = geometry.valueHeadCount
                return ComputeGraph(
                    name: "boundary.delta",
                    inputs: [
                        try value("qk", 2 * geometry.keyWidth), try value("conv", channels),
                        try value("beta", heads), try value("alpha", heads)
                    ],
                    outputs: [try value("o", geometry.valueWidth)],
                    constants: ["bias": try constant("bias", heads), "rate": try constant("rate", heads)],
                    nodes: [
                        GraphNode(
                            operation: .deltaRule,
                            inputs: ["qk", "conv", "beta", "alpha", "bias", "rate"],
                            output: try value("o", geometry.valueWidth), attributes: state)
                    ])
        }
    }

    private func refusal(_ graph: ComputeGraph) async throws -> String? {
        guard let backend = MetalFixtures.backend() else { return "no device" }
        do {
            _ = try await backend.compile(graph)
            return nil
        } catch {
            return "\(error)"
        }
    }

    @Test(arguments: [1, 9, 10])
    func `a convolution of the wrong width is refused, whichever node meets it`(width: Int) async throws {
        let shape = try geometry(width: width)
        for operation in [GraphOperation.convolution, .l2Norm, .deltaRule] {
            let reason = try await refusal(try graph(operation, shape))
            #expect(
                reason?.contains("-tap convolution") == true, "\(operation) at \(width) taps: \(reason ?? "compiled")")
        }
    }

    @Test(arguments: [1, 3, 513, 516])
    func `a key head the kernel cannot hold is refused, whichever node meets it`(
        keyDimension: Int
    ) async throws {
        let shape = try geometry(keyDimension: keyDimension)
        for operation in [GraphOperation.l2Norm, .deltaRule] {
            let reason = try await refusal(try graph(operation, shape))
            #expect(
                reason?.contains("key head of \(keyDimension)") == true,
                "\(operation) at \(keyDimension): \(reason ?? "compiled")")
        }
    }

    @Test(arguments: [2, 8])
    func `the widths at the edges of the domain compile`(width: Int) async throws {
        let reason = try await refusal(try graph(.convolution, try geometry(width: width)))
        #expect(reason == nil, "\(reason ?? "")")
    }
}
