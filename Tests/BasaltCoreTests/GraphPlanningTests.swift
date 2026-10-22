import Testing

import struct Foundation.Data

@testable import BasaltCore

/// A compiling backend that accepts a stated set of operations and nothing
/// else, so a partition can be tested without a model compiler in the loop.
private struct StubGraphBackend: GraphBackend {
    let identifier: BackendIdentifier
    let capabilities: BackendCapabilities
    let supportedOperations: Set<GraphOperation>
    let maximumCompiledConstantBytes: Int

    init(
        identifier: BackendIdentifier,
        operations: Set<GraphOperation>,
        maximumCompiledConstantBytes: Int = .max,
        performance: PerformanceProfile
    ) {
        self.identifier = identifier
        self.supportedOperations = operations
        self.maximumCompiledConstantBytes = maximumCompiledConstantBytes
        self.capabilities = BackendCapabilities(
            supportedKinds: Set(OperationKind.allCases),
            supportedActivationTypes: [.float16],
            supportedQuantisations: QuantisationScheme.ggufSchemes,
            maxWorkingSetBytes: .max, maxAllocationBytes: .max,
            execution: .perDevice, preferredThreadCount: 1, affinity: .computeBound,
            performance: performance,
            participation: [.perOperation, .compiledSubgraph])
    }

    func compile(_ graph: ComputeGraph) async throws(EngineError) -> any CompiledGraph {
        guard canCompile(graph) else {
            throw EngineError.unsupportedOperation(
                backend: identifier.rawValue, operation: graph.name)
        }
        return StubCompiledGraph(
            backend: identifier, coveredNodes: 0 ..< graph.nodes.count,
            dispatchOverheadSeconds: capabilities.performance.submissionOverheadSeconds)
    }

    private func refuse(_ what: String) -> EngineError {
        .unsupportedOperation(backend: identifier.rawValue, operation: what)
    }

    func matrixMultiply(
        _ request: MatrixMultiplyRequest, into output: inout MutableTensor
    ) throws(EngineError) { throw refuse("gemm") }
    func rmsNorm(
        _ request: NormalisationRequest, into output: inout MutableTensor
    ) throws(EngineError) { throw refuse("rmsNorm") }
    func softmax(
        _ request: SoftmaxRequest, into output: inout MutableTensor
    ) throws(EngineError) { throw refuse("softmax") }
    func rotaryEmbedding(
        _ request: RotaryRequest, into output: inout MutableTensor
    ) throws(EngineError) { throw refuse("rope") }
    func activation(
        _ request: ActivationRequest, into output: inout MutableTensor
    ) throws(EngineError) { throw refuse("activation") }
    func dequantise(
        _ view: TensorView, into output: inout MutableTensor
    ) throws(EngineError) { throw refuse("dequantise") }
}

private struct StubCompiledGraph: CompiledGraph {
    let backend: BackendIdentifier
    let coveredNodes: Range<Int>
    let dispatchOverheadSeconds: Double

    func execute(
        inputs: [String: TensorView], outputs: inout [String: MutableTensor],
        cache: (any KeyValueCache)?
    ) throws(EngineError) {}
}

@Suite("Graph planning")
struct GraphPlanningTests {
    /// A transformer block's shape: a normalisation, four projections, an
    /// attention softmax, a rotary embedding, and a gated feed-forward.
    private func block() throws -> ComputeGraph {
        let shape = try TensorShape([64, 1])
        func value(_ name: String) -> GraphValue {
            GraphValue(name: name, shape: shape, dataType: .float16)
        }
        let operations: [(GraphOperation, String)] = [
            (.rmsNorm, "n1"), (.matmul, "q"), (.matmul, "k"), (.rope, "qr"),
            (.matmul, "scores"), (.softmax, "attn"), (.matmul, "out"),
            (.add, "res"), (.rmsNorm, "n2"), (.matmul, "gate"), (.silu, "act"),
            (.matmul, "down"), (.add, "res2")
        ]
        var nodes: [GraphNode] = []
        var previous = "x"
        for (operation, name) in operations {
            nodes.append(
                GraphNode(operation: operation, inputs: [previous], output: value(name)))
            previous = name
        }
        return ComputeGraph(
            name: "block", inputs: [value("x")], outputs: [value("res2")], nodes: nodes)
    }

    @Test func `a graph with every operation supported compiles as one region`() throws {
        // The whole point: one dispatch instead of thirteen. At a floor of
        // 89-116 µs each, thirteen dispatches is 1.5 ms per block, and 32
        // blocks would be 48 ms per token.
        let sut = BackendDispatcher(backends: [
            StubGraphBackend(
                identifier: "ane.compiled", operations: Set(GraphOperation.allCases),
                performance: .measured(gflops: 9534, bandwidthGBs: 27.5, overheadSeconds: 8.9e-5))
        ])
        let plan = sut.plan(try block())
        #expect(plan.regions.count == 1)
        #expect(plan.regions[0].nodes == 0 ..< 13)
        #expect(plan.fallbackNodes.isEmpty)
        #expect(plan.dispatchCount == 1)
    }

    @Test func `a graph is split around the operations a backend cannot lower`() throws {
        // The rotary embedding is not in the accelerator's accepted set, so the
        // block splits into the run before it and the run after it. Three
        // dispatches, not thirteen.
        var accepted = Set(GraphOperation.allCases)
        accepted.remove(.rope)
        let sut = BackendDispatcher(backends: [
            StubGraphBackend(
                identifier: "ane.compiled", operations: accepted,
                performance: .measured(gflops: 9534, bandwidthGBs: 27.5, overheadSeconds: 8.9e-5))
        ])
        let plan = sut.plan(try block())
        #expect(plan.regions.count == 2)
        #expect(plan.regions[0].nodes == 0 ..< 3)
        #expect(plan.regions[1].nodes == 4 ..< 13)
        #expect(plan.fallbackNodes == [3])
        #expect(plan.dispatchCount == 3)
    }

    @Test func `a lone supported node is left to the per-operation path`() throws {
        // Compiling one node buys nothing: it pays the same dispatch floor as
        // the primitive would and adds a compile on top.
        let sut = BackendDispatcher(backends: [
            StubGraphBackend(
                identifier: "ane.compiled", operations: [.softmax],
                performance: .measured(gflops: 9534, bandwidthGBs: 27.5))
        ])
        let plan = sut.plan(try block())
        #expect(plan.regions.isEmpty)
        #expect(plan.fallbackNodes.count == 13)
    }

    @Test func `a backend that compiles nothing leaves the whole graph to primitives`() throws {
        let sut = BackendDispatcher(backends: [
            StubBackend(identifier: "cpu", performance: .measured(gflops: 1, bandwidthGBs: 1))
        ])
        let plan = sut.plan(try block())
        #expect(plan.regions.isEmpty)
        #expect(plan.fallbackNodes.count == 13)
        #expect(plan.dispatchCount == 13)
    }

    @Test func `the backend that takes the longer region wins it`() throws {
        var narrow = Set(GraphOperation.allCases)
        narrow.remove(.matmul)
        let sut = BackendDispatcher(backends: [
            StubGraphBackend(
                identifier: "narrow", operations: narrow,
                performance: .measured(gflops: 1, bandwidthGBs: 1)),
            StubGraphBackend(
                identifier: "wide", operations: Set(GraphOperation.allCases),
                performance: .measured(gflops: 1, bandwidthGBs: 1))
        ])
        let plan = sut.plan(try block())
        #expect(plan.regions.count == 1)
        #expect(plan.regions[0].backend == "wide")
    }

    @Test func `a region larger than the compiled-weight limit is refused`() throws {
        // Weights become resident constants, so a region is bounded by what the
        // unit can hold rather than by what the machine can allocate.
        let sut = StubGraphBackend(
            identifier: "tiny", operations: Set(GraphOperation.allCases),
            maximumCompiledConstantBytes: 16,
            performance: .measured(gflops: 1, bandwidthGBs: 1))
        let descriptor = try TensorDescriptor(
            name: "w", shape: TensorShape([64, 64]), quantisation: .none(.float16),
            dataOffset: 0)
        let weight = try TensorView(
            descriptor: descriptor, bytes: Data(count: descriptor.byteCount))
        let graph = ComputeGraph(
            name: "big",
            inputs: [GraphValue(name: "x", shape: try TensorShape([64]), dataType: .float16)],
            outputs: [GraphValue(name: "y", shape: try TensorShape([64]), dataType: .float16)],
            constants: ["w": weight],
            nodes: [
                GraphNode(
                    operation: .matmul, inputs: ["x", "w"],
                    output: GraphValue(
                        name: "y", shape: try TensorShape([64]), dataType: .float16))
            ])
        #expect(!sut.canCompile(graph))
        #expect(graph.constantByteCount == 8192)
    }

    @Test func `a graph that reads an undefined value is refused before lowering`() throws {
        // A lowering failure inside a model compiler produces a diagnostic
        // nobody here can read, so the cheap structural check happens first.
        let shape = try TensorShape([4])
        let graph = ComputeGraph(
            name: "broken",
            inputs: [GraphValue(name: "x", shape: shape, dataType: .float16)],
            outputs: [GraphValue(name: "y", shape: shape, dataType: .float16)],
            nodes: [
                GraphNode(
                    operation: .add, inputs: ["x", "missing"],
                    output: GraphValue(name: "y", shape: shape, dataType: .float16))
            ])
        #expect(throws: EngineError.self) { try graph.validate() }
    }

    @Test func `a graph whose output is never produced is refused`() throws {
        let shape = try TensorShape([4])
        let graph = ComputeGraph(
            name: "dangling",
            inputs: [GraphValue(name: "x", shape: shape, dataType: .float16)],
            outputs: [GraphValue(name: "z", shape: shape, dataType: .float16)],
            nodes: [
                GraphNode(
                    operation: .identity, inputs: ["x"],
                    output: GraphValue(name: "y", shape: shape, dataType: .float16))
            ])
        #expect(throws: EngineError.self) { try graph.validate() }
    }

    @Test func `a well-formed block validates`() throws {
        #expect(throws: Never.self) { try block().validate() }
    }
}
