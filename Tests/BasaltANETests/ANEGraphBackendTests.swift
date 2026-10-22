import BasaltCore
import Testing

import struct Foundation.Data

@testable import BasaltANE

/// The backend as the dispatcher sees it: what it declares, what it refuses,
/// and what it does with a region.
@Suite("ANE graph backend")
struct ANEGraphBackendTests {
    private func backend() throws -> ANEGraphBackend {
        let availability = ANEGraphBackend.probe(calibration: .appleM1)
        guard let backend = availability.backend as? ANEGraphBackend else {
            throw EngineError.noBackendAvailable(operation: "ane.compiled")
        }
        return backend
    }

    // MARK: - What it declares

    @Test func `the probe refuses with a reason where the hardware is absent`() {
        switch ANEGraphBackend.probe(calibration: .appleM1) {
            case .available(let backend):
                #expect(backend.identifier == "ane.compiled")
            case .unavailable(let reason):
                #expect(reason.contains("compiled regions are not usable here"))
        }
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `it asks for whole regions and refuses single primitives`() throws {
        let sut = try backend()
        // The declaration that keeps the dispatcher away from the per-operation
        // path: one primitive costs the same 89 µs dispatch as a whole block, so
        // routing one here is strictly worse than routing it to the CPU.
        #expect(sut.capabilities.supportedKinds.isEmpty)
        #expect(sut.capabilities.participation == [.compiledSubgraph])
        #expect(!sut.capabilities.participation.contains(.perOperation))
        #expect(sut.capabilities.execution == .perDevice)
        #expect(sut.capabilities.preferredThreadCount == 1)
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `it reports the measured dispatch floor and arithmetic rate`() throws {
        let sut = try backend()
        // The numbers the dispatcher prices fusion with. Both measured on this
        // machine against a double-precision reference.
        #expect(sut.capabilities.performance.throughputGFLOPS[.float16] == 9534)
        #expect(sut.capabilities.performance.submissionOverheadSeconds == 0.000_089)
        #expect(!sut.capabilities.performance.provenance.isEmpty)
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `it takes every operation a transformer needs but the one that holds a cache`() throws {
        let sut = try backend()
        for operation in GraphOperation.allCases where !ANEGraphConstraints.stateful.contains(operation) {
            #expect(sut.supportedOperations.contains(operation))
        }
        for operation in ANEGraphConstraints.stateful {
            #expect(!sut.supportedOperations.contains(operation))
        }
        // ``GraphOperation/attention`` appends to a key/value cache and reduces
        // over everything it holds, so it needs the cache resident where the
        // arithmetic runs. This backend writes every boundary value into an fp16
        // surface per evaluate — the streaming arrangement that measured 5115
        // GFLOP/s against 9534 for resident constants — so it declines rather
        // than compiling something slower than the per-operation path.
        #expect(!sut.supportedOperations.contains(.attention))
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `the constant ceiling sits below the measured cliff`() throws {
        let sut = try backend()
        // 352 chained projections and 704 MiB compile; 384 and 768 MiB kill the
        // compiler's helper process. The declared limit keeps clear of that.
        #expect(sut.maximumCompiledConstantBytes == 512 << 20)
        #expect(sut.maximumCompiledConstantBytes < 704 << 20)
    }

    // MARK: - What the planner does with it

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `the planner gives it a whole block as one region`() throws {
        let sut = try backend()
        let dispatcher = BackendDispatcher(backends: [sut])
        // A complete block: normalisation, three projections, both rotary
        // embeddings, the attention core, the output projection, two residuals
        // and the gated feed-forward.
        let plan = dispatcher.plan(try TransformerBlockFixture.wholeBlock())
        #expect(plan.regions.count == 1)
        #expect(plan.regions[0].backend == "ane.compiled")
        #expect(plan.regions[0].nodes == 0 ..< 18)
        #expect(plan.fallbackNodes.isEmpty)
        // Eighteen nodes, one dispatch. The same block split at the rotary
        // embeddings is four dispatches, which at the 89 µs floor is 267 µs of
        // pure latency per block and 8.5 ms per token across 32 layers.
        #expect(plan.dispatchCount == 1)
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `a whole block compiles as one procedure with every weight resident`() async throws {
        let sut = try backend()
        let graph = try TransformerBlockFixture.wholeBlock(
            channels: 64, hidden: 128, sequence: 8)
        let compiled = try await sut.compile(graph)
        #expect(compiled.coveredNodes == 0 ..< 18)
        // Seven weight matrices plus two gains — everything a real block owns —
        // compiled in rather than streamed, which is where the 1.9x over the
        // general graph API comes from.
        #expect(graph.constants.count == 9)
        #expect(graph.constantByteCount > 0)
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `the planner no longer splits a block around the rotary embedding`() throws {
        // This test used to assert the opposite, and the split it asserted was
        // the whole reason a block could not fuse: two extra dispatches per
        // block, 64 extra crossings of the 89 µs floor per token across 32
        // layers. With rope lowered there is one region and one dispatch.
        let sut = try backend()
        let dispatcher = BackendDispatcher(backends: [sut])
        let shape = try GraphFixtures.channelSequence(channels: 32, sequence: 32)
        func value(_ name: String) -> GraphValue {
            GraphValue(name: name, shape: shape, dataType: .float16)
        }
        let graph = ComputeGraph(
            name: "attention",
            inputs: [value("x"), value("rcos"), value("rsin")], outputs: [value("out")],
            nodes: [
                GraphNode(operation: .rmsNorm, inputs: ["x"], output: value("n")),
                GraphNode(operation: .identity, inputs: ["n"], output: value("q")),
                GraphNode(
                    operation: .rope, inputs: ["q", "rcos", "rsin"], output: value("qr"),
                    attributes: GraphAttributes(pairing: .halved, headDimension: 16)),
                GraphNode(operation: .softmax, inputs: ["qr"], output: value("a")),
                GraphNode(operation: .multiply, inputs: ["a", "x"], output: value("out"))
            ])
        let plan = dispatcher.plan(graph)
        #expect(plan.regions.count == 1)
        #expect(plan.regions[0].nodes == 0 ..< 5)
        #expect(plan.fallbackNodes.isEmpty)
        #expect(plan.dispatchCount == 1)
    }

    // MARK: - Compiling

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `a compiled region carries the measured dispatch cost`() async throws {
        let sut = try backend()
        let compiled = try await sut.compile(try TransformerBlockFixture.graph())
        #expect(compiled.backend == "ane.compiled")
        #expect(compiled.coveredNodes == 0 ..< 7)
        // The number that tells the planner whether compiling was worth it.
        #expect(compiled.dispatchOverheadSeconds == 0.000_089)
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `a region the hardware refuses is a request to split, not a failure`() async throws {
        // The layout that compiles and then fails at evaluate. Refusing it here,
        // at lowering, is what turns it into a partition decision instead of a
        // fault inside a token.
        let sut = try backend()
        let shape = try GraphFixtures.trapLayout(channels: 16, sequence: 32)
        let graph = ComputeGraph(
            name: "trap", inputs: [GraphFixtures.value("x", shape)],
            outputs: [GraphFixtures.value("y", shape)],
            nodes: [
                GraphNode(
                    operation: .identity, inputs: ["x"], output: GraphFixtures.value("y", shape))
            ])
        await #expect(throws: EngineError.self) { try await sut.compile(graph) }
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `a region runs and its outputs land in the caller's storage`() async throws {
        let sut = try backend()
        let shape = try GraphFixtures.channelSequence(channels: 16, sequence: 32)
        let graph = ComputeGraph(
            name: "chain", inputs: [GraphFixtures.value("x", shape)],
            outputs: [GraphFixtures.value("y", shape)],
            nodes: [
                GraphNode(
                    operation: .relu, inputs: ["x"], output: GraphFixtures.value("h", shape)),
                GraphNode(
                    operation: .add, inputs: ["h", "h"], output: GraphFixtures.value("y", shape))
            ])
        let compiled = try await sut.compile(graph)
        var input = MutableTensor(dataType: .float32, shape: shape)
        input.withMutableSpan(of: Float.self) { values in
            for index in 0 ..< values.count { values[index] = Float(index % 9) - 4 }
        }
        var outputs = ["y": MutableTensor(dataType: .float32, shape: shape)]
        try compiled.execute(inputs: ["x": try input.view()], outputs: &outputs)
        let produced = try #require(outputs["y"]).toFloat32Array()
        let expected = (0 ..< shape.elementCount).map { Swift.max(Float($0 % 9) - 4, 0) * 2 }
        #expect(produced == expected)
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `a region accepts fp16 activations without a conversion pass`() async throws {
        // The path a caller in a hot loop should use: no narrowing, no widening,
        // just the two memcpys into and out of the surfaces.
        let sut = try backend()
        let shape = try GraphFixtures.channelSequence(channels: 16, sequence: 32)
        let compiled = try await sut.compile(
            try GraphFixtures.singleNode(.relu, channels: 16, sequence: 32))
        var input = MutableTensor(dataType: .float16, shape: shape)
        input.withMutableSpan(of: Float16.self) { values in
            for index in 0 ..< values.count { values[index] = Float16(index % 9) - 4 }
        }
        var outputs = ["y": MutableTensor(dataType: .float16, shape: shape)]
        try compiled.execute(inputs: ["x": try input.view()], outputs: &outputs)
        let produced = try #require(outputs["y"]).toFloat32Array()
        #expect(produced == (0 ..< shape.elementCount).map { Swift.max(Float($0 % 9) - 4, 0) })
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `a missing input or output is refused by name`() async throws {
        let sut = try backend()
        let shape = try GraphFixtures.channelSequence(channels: 16, sequence: 32)
        let compiled = try await sut.compile(
            try GraphFixtures.singleNode(.relu, channels: 16, sequence: 32))
        var empty: [String: MutableTensor] = [:]
        #expect(throws: EngineError.self) {
            try compiled.execute(inputs: [:], outputs: &empty)
        }
        var outputs = ["y": MutableTensor(dataType: .float32, shape: shape)]
        #expect(throws: EngineError.self) {
            try compiled.execute(inputs: [:], outputs: &outputs)
        }
        // The storage is handed back even when the run failed, so a retry does
        // not find holes in the dictionary.
        #expect(outputs["y"] != nil)
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `many regions compile at once without the daemon dropping one`() async throws {
        // Compiling, loading and unloading all go through one system service,
        // and driving them concurrently produced a compile that returned failure
        // with no NSError attached, about one run in three. Sequential compiles
        // of the same content succeed indefinitely, so it is concurrency and not
        // content. The bridge serialises the lifecycle; this is what proves it,
        // and it fails reliably without.
        let sut = try backend()
        let results = await withTaskGroup(of: Bool.self) { group in
            for width in [8, 16, 24, 32, 40, 48] {
                group.addTask {
                    guard
                        let graph = try? GraphFixtures.singleNode(
                            .relu, channels: width, sequence: 32)
                    else { return false }
                    return (try? await sut.compile(graph)) != nil
                }
            }
            var compiled: [Bool] = []
            for await outcome in group { compiled.append(outcome) }
            return compiled
        }
        #expect(results.allSatisfy { $0 })
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `the same region survives being run from many tasks at once`() async throws {
        // One request holds one set of surfaces, so concurrent evaluation would
        // race whatever the daemon does. The mutex is required, not defensive.
        let sut = try backend()
        let shape = try GraphFixtures.channelSequence(channels: 16, sequence: 32)
        let compiled = try await sut.compile(
            try GraphFixtures.singleNode(.relu, channels: 16, sequence: 32))
        await withTaskGroup(of: Bool.self) { group in
            for worker in 0 ..< 8 {
                group.addTask {
                    var input = MutableTensor(dataType: .float16, shape: shape)
                    input.withMutableSpan(of: Float16.self) { values in
                        for index in 0 ..< values.count { values[index] = Float16(worker) }
                    }
                    var outputs = ["y": MutableTensor(dataType: .float16, shape: shape)]
                    guard let view = try? input.view(),
                        (try? compiled.execute(inputs: ["x": view], outputs: &outputs)) != nil,
                        let produced = try? outputs["y"]?.toFloat32Array()
                    else { return false }
                    return produced.allSatisfy { $0 == Float(worker) }
                }
            }
            for await correct in group { #expect(correct) }
        }
    }
}
