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
/// **What used to limit fusion is gone.** ``GraphOperation/rope`` was recorded
/// as having no MIL spelling and split every block of every model using rotary
/// embedding; it lowers to a grouped convolution, so the unit that stacks here
/// is now a *whole block* — attention with both rotary embeddings, the attention
/// core, and the feed-forward — rather than a feed-forward on its own.
@Suite("fusion ceiling")
struct FusionCeilingTests {
    /// `blocks` whole transformer blocks chained through their residuals.
    ///
    /// Every value is renamed per block except the two rotary tables, which are
    /// shared liveins — and the rotation constant the rope nodes read, which is
    /// named by its geometry and is therefore packed once for the whole stack
    /// however many blocks read it.
    ///
    /// - Complexity: O(*blocks* · *nodes*) plus one copy of each weight.
    static func stacked(
        blocks: Int, channels: Int, hidden: Int, sequence: Int
    ) throws -> ComputeGraph {
        let wide = try GraphFixtures.channelSequence(channels: channels, sequence: sequence)
        var constants: [String: TensorView] = [:]
        var nodes: [GraphNode] = []
        var previous = "x"
        for block in 0 ..< blocks {
            let template = try TransformerBlockFixture.wholeBlock(
                channels: channels, hidden: hidden, sequence: sequence)
            for (name, view) in template.constants { constants["b\(block).\(name)"] = view }
            for node in template.nodes {
                let inputs = node.inputs.map { name -> String in
                    if name == "rcos" || name == "rsin" { return name }
                    if name == "x" { return previous }
                    return "b\(block).\(name)"
                }
                nodes.append(
                    GraphNode(
                        operation: node.operation, inputs: inputs,
                        output: GraphValue(
                            name: "b\(block).\(node.output.name)", shape: node.output.shape,
                            dataType: node.output.dataType),
                        attributes: node.attributes))
            }
            previous = "b\(block).block_out"
        }
        return ComputeGraph(
            name: "stack",
            inputs: [
                GraphFixtures.value("x", wide), GraphFixtures.value("rcos", wide),
                GraphFixtures.value("rsin", wide)
            ],
            outputs: [GraphFixtures.value(previous, wide)],
            constants: constants, nodes: nodes)
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `many stacked whole blocks compile as one procedure`() async throws {
        guard let sut = ANEGraphBackend.probe(calibration: .appleM1).backend as? ANEGraphBackend
        else { return }
        // Eight whole blocks: 144 nodes, 56 of them weight-bearing, 48 MiB
        // resident. Modest on purpose — the sweep to the byte ceiling lives in
        // the benchmark target, where a two-minute compile belongs.
        let graph = try Self.stacked(blocks: 8, channels: 512, hidden: 1376, sequence: 8)
        #expect(graph.nodes.count == 144)
        let compiled = try await sut.compile(graph)
        #expect(compiled.coveredNodes == 0 ..< 144)
        #expect(compiled.dispatchOverheadSeconds == ANEGraphConstraints.dispatchOverheadSeconds)
    }

    @Test func `the rotation is packed once however many blocks read it`() throws {
        // Sixteen blocks hold thirty-two rope nodes of identical geometry. A
        // copy each would be dead weight against the one budget that binds.
        let graph = try Self.stacked(blocks: 16, channels: 512, hidden: 1376, sequence: 8)
        let program = try MILLowering.lower(graph)
        let body = GraphFixtures.body(of: program.text)
        #expect(body.count { $0.contains("rope_rotation_halved_512x1") == true } == 33)
        #expect(body.count { $0.contains("rope_rotation_halved_512x1 = const()") } == 1)
        // Everything the packed blob holds beyond the graph's own weights is one
        // 512x512 rotation, plus the header table and the 4 KiB alignment each
        // constant is padded to. A second rotation would not fit in that.
        let overhead = program.constantByteCount - graph.constantByteCount
        #expect(overhead >= 512 * 512 * 2)
        #expect(overhead < 2 * 512 * 512 * 2)
    }

    @Test func `the declared byte ceiling is what refuses a larger stack`() throws {
        // Not the node count, and not the hardware: 96 whole blocks at 512 wide
        // is 579 MiB and is refused by this backend's own limit, which sits
        // deliberately below the measured cliff at 704 MiB.
        let sut = try #require(
            ANEGraphBackend.probe(calibration: .appleM1).backend as? ANEGraphBackend)
        let graph = try Self.stacked(blocks: 96, channels: 512, hidden: 1376, sequence: 8)
        #expect(graph.nodes.count == 1728)
        #expect(graph.constantByteCount > sut.maximumCompiledConstantBytes)
        #expect(graph.constantByteCount < 704 << 20)
    }
}
