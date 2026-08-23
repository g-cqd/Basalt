import BasaltCore
import Testing

@testable import BasaltANE

/// How much of a model this hardware will take as one procedure.
///
/// The answer is "more than a model has", and the constraint is not the one the
/// notes this backend was built from predicted. Node count never binds: 448
/// nodes fuse. Resident weight bytes do, at a cliff between 704 MiB (compiles)
/// and 768 MiB (kills the compiler's helper process).
///
/// What actually limits fusion is ``GraphOperation/rope``, which has no MIL
/// spelling at all and splits every block of every model using rotary
/// embedding.
@Suite("fusion ceiling")
struct FusionCeilingTests {
    /// `blocks` pre-norm gated feed-forwards chained through their residuals.
    static func stacked(
        blocks: Int, channels: Int, hidden: Int, sequence: Int
    ) throws -> ComputeGraph {
        let wide = try GraphFixtures.channelSequence(channels: channels, sequence: sequence)
        let inner = try GraphFixtures.channelSequence(channels: hidden, sequence: sequence)
        func value(_ name: String, _ shape: TensorShape) -> GraphValue {
            GraphValue(name: name, shape: shape, dataType: .float16)
        }
        var constants: [String: TensorView] = [:]
        var nodes: [GraphNode] = []
        var previous = "x"
        for block in 0..<blocks {
            let names = (0..<4).map { "b\(block).w\($0)" }
            let sizes = [channels, hidden * channels, hidden * channels, channels * hidden]
            for (index, name) in names.enumerated() {
                constants[name] = try GraphFixtures.constant(
                    name, elementCount: sizes[index], seed: block * 4 + index + 1)
            }
            nodes += [
                GraphNode(
                    operation: .rmsNorm, inputs: [previous, names[0]],
                    output: value("b\(block).n", wide),
                    attributes: GraphAttributes(epsilon: 1e-5)),
                GraphNode(
                    operation: .matmul, inputs: ["b\(block).n", names[1]],
                    output: value("b\(block).g", inner)),
                GraphNode(
                    operation: .matmul, inputs: ["b\(block).n", names[2]],
                    output: value("b\(block).u", inner)),
                GraphNode(
                    operation: .silu, inputs: ["b\(block).g"],
                    output: value("b\(block).a", inner)),
                GraphNode(
                    operation: .multiply, inputs: ["b\(block).a", "b\(block).u"],
                    output: value("b\(block).p", inner)),
                GraphNode(
                    operation: .matmul, inputs: ["b\(block).p", names[3]],
                    output: value("b\(block).d", wide)),
                GraphNode(
                    operation: .add, inputs: [previous, "b\(block).d"],
                    output: value("b\(block).out", wide)),
            ]
            previous = "b\(block).out"
        }
        return ComputeGraph(
            name: "stack", inputs: [value("x", wide)], outputs: [value(previous, wide)],
            constants: constants, nodes: nodes)
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `many stacked blocks compile as one procedure`() async throws {
        guard let sut = ANEGraphBackend.probe(calibration: .appleM1).backend as? ANEGraphBackend
        else { return }
        // 32 blocks: 224 nodes, 96 of them weight-bearing, 129 MiB resident.
        // More blocks than most models have, in one dispatch.
        let graph = try Self.stacked(blocks: 32, channels: 512, hidden: 1376, sequence: 32)
        #expect(graph.nodes.count == 224)
        let compiled = try await sut.compile(graph)
        #expect(compiled.coveredNodes == 0..<224)
        #expect(compiled.dispatchOverheadSeconds == ANEGraphConstraints.dispatchOverheadSeconds)
    }

    @Test func `the declared byte ceiling is what refuses a larger stack`() throws {
        // Not the node count, and not the hardware: a 32-block stack at 1024
        // wide is 516 MiB and is refused by this backend's own limit, which sits
        // deliberately below the measured cliff at 704 MiB.
        let sut = try #require(
            ANEGraphBackend.probe(calibration: .appleM1).backend as? ANEGraphBackend)
        let graph = try Self.stacked(blocks: 32, channels: 1024, hidden: 2752, sequence: 32)
        #expect(graph.nodes.count == 224)
        #expect(graph.constantByteCount > sut.maximumCompiledConstantBytes)
        #expect(graph.constantByteCount < 704 << 20)
    }
}
