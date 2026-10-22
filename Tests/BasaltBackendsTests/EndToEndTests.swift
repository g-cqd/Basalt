import BasaltCore
import BasaltFormats
import Foundation
import Testing

@testable import BasaltBackends

/// The whole stack, exercised on real files: two formats, capability-driven
/// dispatch, and one transformer block that never learns which is which.
@Suite("End to end")
struct EndToEndTests {
    private func dispatcher() -> BackendDispatcher {
        let (sut, _) = BackendDispatcher.discovering([ReferenceBackend.self, SMEBackend.self])
        return sut
    }

    private func loader() -> ModelLoader {
        ModelLoader(formats: [GGUFFormat.self, MLXFormat.self])
    }

    /// A cache for this model, large enough for anything these tests run.
    private func cache(
        for architecture: ArchitectureMetadata, capacity: Int = 16,
        eviction: KeyValueCacheEviction = .refuse
    ) throws -> InMemoryKeyValueCache {
        try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: architecture, capacity: capacity, eviction: eviction,
                budgetBytes: 1 << 30))
    }

    private func hidden(width: Int, tokens: Int, seed: UInt64) throws -> TensorView {
        // Small magnitudes: a normalisation immediately follows, so the scale
        // is irrelevant, and keeping it near unit avoids an fp16 fixture
        // rounding differently than the fp32 one for reasons unrelated to the
        // layer.
        try TensorFixtures.float32(
            TensorFixtures.values(count: width * tokens, seed: seed, scale: 0.5),
            shape: [width, tokens])
    }

    @Test func `discovery keeps the oracle and drops the absent matrix unit`() {
        let (sut, rejected) = BackendDispatcher.discovering([
            ReferenceBackend.self, SMEBackend.self
        ])
        #expect(sut.backends.map(\.identifier) == ["cpu.neon.reference"])
        #expect(rejected[SMEBackend.backendIdentifier] != nil)
    }

    @Test func `the loader identifies each file without being told`() throws {
        let gguf = try ModelFixtures.require(ModelFixtures.gguf("Q8_0"), "download")
        #expect(loader().format(for: gguf) == "gguf")
        if let mlx = ModelFixtures.mlxDirectory {
            #expect(loader().format(for: mlx) == "mlx")
        }
    }

    @Test func `a GGUF block runs forward through the dispatcher`() throws {
        let url = try ModelFixtures.require(ModelFixtures.gguf("Q8_0"), "download")
        let weights = try loader().load(at: url)
        let sut = try TransformerLayer(layer: 0, of: weights, dispatcher: dispatcher())

        let tokens = 3
        let width = weights.architecture.embeddingDimension
        let store = try cache(for: weights.architecture)
        let output = try sut.forward(
            hidden: try hidden(width: width, tokens: tokens, seed: 5),
            positions: Array(0 ..< tokens), cache: store)

        #expect(output.elementCount == width * tokens)
        // The block appended what it computed: three positions in, three
        // positions cached, and the cache now prices the next token.
        #expect(store.length(ofLayer: 0) == tokens)
        #expect(store.bytesReadPerToken == store.shape.bytesRead(length: tokens))
        let values = try output.toFloat32Array()
        #expect(values.allSatisfy { $0.isFinite })
        // A residual stream that came out identically zero would mean the block
        // never ran; one that came out enormous would mean a normalisation was
        // skipped.
        let magnitude = values.reduce(0) { $0 + abs($1) } / Float(values.count)
        #expect(magnitude > 1e-4)
        #expect(magnitude < 100)
    }

    @Test func `an MLX block runs forward through the same code path`() throws {
        let directory = try #require(ModelFixtures.mlxDirectory, "no MLX model in the HF cache")
        let weights = try loader().load(at: directory)
        // Layer 0 of a 3B model at 3072 wide: one token, because the oracle is
        // two orders below the machine's ceiling and this is a correctness
        // check, not a benchmark.
        let sut = try TransformerLayer(layer: 0, of: weights, dispatcher: dispatcher())
        let width = weights.architecture.embeddingDimension
        let output = try sut.forward(
            hidden: try hidden(width: width, tokens: 1, seed: 6), positions: [0],
            cache: try cache(for: weights.architecture))

        #expect(output.elementCount == width)
        let values = try output.toFloat32Array()
        #expect(values.allSatisfy { $0.isFinite })
        #expect(values.contains { $0 != 0 })
    }

    @Test func `the same block at two bit rates agrees within the quantisation budget`() throws {
        // The cross-check the phase is for. Two files, quantised independently
        // by llama.cpp from the same weights, run through the same block. They
        // must agree to within what 8-bit quantisation costs — and disagreeing
        // by more would mean the block reads a tensor differently depending on
        // its packing, which is exactly the bug a format-blind runtime is
        // supposed to make impossible.
        let reference = try loader()
            .load(
                at: try ModelFixtures.require(ModelFixtures.gguf("f16"), "download"))
        let quantised = try loader()
            .load(
                at: try ModelFixtures.require(ModelFixtures.gguf("Q8_0"), "download"))

        let width = reference.architecture.embeddingDimension
        let tokens = 2
        let input = try hidden(width: width, tokens: tokens, seed: 7)
        let positions = Array(0 ..< tokens)

        let exact = try TransformerLayer(layer: 0, of: reference, dispatcher: dispatcher())
            .forward(
                hidden: input, positions: positions,
                cache: try cache(for: reference.architecture)
            )
            .toFloat32Array()
        let approximate = try TransformerLayer(layer: 0, of: quantised, dispatcher: dispatcher())
            .forward(
                hidden: input, positions: positions,
                cache: try cache(for: quantised.architecture)
            )
            .toFloat32Array()

        #expect(exact.count == approximate.count)
        var squaredError: Double = 0
        var squaredSignal: Double = 0
        for index in 0 ..< exact.count {
            let difference = Double(exact[index] - approximate[index])
            squaredError += difference * difference
            squaredSignal += Double(exact[index]) * Double(exact[index])
        }
        let relative = (squaredError / squaredSignal).squareRoot()
        // Q8_0 weights decode to within 0.004 relative RMS of fp16, and a block
        // is nine projections deep, so the error compounds but stays small. A
        // layout bug lands at or above 1.0.
        #expect(relative < 0.02, "block output differed by \(relative) relative RMS")
        #expect(relative > 0, "the two builds cannot be bit-identical")
    }

    @Test func `both formats resolve their tensors under the same runtime`() throws {
        // Format-blindness, asserted where it actually matters: the runtime
        // finds a block's nine tensors in a file that spells them
        // `blk.0.attn_q.weight` and in one that spells them
        // `model.layers.0.self_attn.q_proj.weight`, with no branch on format.
        let gguf = try loader()
            .load(
                at: try ModelFixtures.require(ModelFixtures.gguf("Q4_K_M"), "download"))
        let ggufNames = try LayerTensorNames(layer: 0, in: gguf)
        #expect(ggufNames.query == "blk.0.attn_q.weight")
        #expect(ggufNames.all.allSatisfy { gguf.contains($0) })

        let directory = try #require(ModelFixtures.mlxDirectory, "no MLX model in the HF cache")
        let mlx = try loader().load(at: directory)
        let mlxNames = try LayerTensorNames(layer: 0, in: mlx)
        #expect(mlxNames.query == "model.layers.0.self_attn.q_proj.weight")
        #expect(mlxNames.all.allSatisfy { mlx.contains($0) })
    }

    @Test func `a model without a recognisable block is refused, naming what was sought`() throws {
        let weights = try loader()
            .load(
                at: try ModelFixtures.require(ModelFixtures.gguf("Q4_0"), "download"))
        #expect(throws: EngineError.missingTensor(name: "blk.999.attn_q.weight")) {
            try LayerTensorNames(layer: 999, in: weights)
        }
    }

    @Test func `every operation the block issues finds a backend`() throws {
        // The dispatcher must have an answer for each primitive at the shapes a
        // real model produces, or the block fails partway through with a model
        // already loaded.
        let weights = try loader()
            .load(
                at: try ModelFixtures.require(ModelFixtures.gguf("Q6_K"), "download"))
        let sut = dispatcher()
        let architecture = weights.architecture
        let descriptors = [
            OperationDescriptor(
                kind: .rmsNorm, rows: 1, columns: architecture.embeddingDimension,
                inner: architecture.embeddingDimension),
            OperationDescriptor(
                kind: .gemv, rows: 1, columns: architecture.embeddingDimension,
                inner: architecture.embeddingDimension, weightQuantisation: .q6_K),
            OperationDescriptor(kind: .rope, rows: 1, columns: 64, inner: 64),
            OperationDescriptor(kind: .softmax, rows: 1, columns: 8, inner: 8),
            OperationDescriptor(kind: .activation, rows: 1, columns: 1536, inner: 1),
            OperationDescriptor(
                kind: .dequantise, rows: 256, columns: 1, inner: 1,
                weightQuantisation: .q6_K),
            // The attention reduction, priced with the cache behind it. It is
            // the one operation whose cost depends on how far into the
            // conversation the block is, so it is the one most likely to find
            // no backend late rather than early.
            OperationDescriptor(
                kind: .gemv, rows: 1, columns: 2048, inner: architecture.headDimension,
                batchCount: architecture.headCount, weightQuantisation: .none(.float16),
                keyValueCacheByteCount: architecture.keyValueCacheBytesPerToken(
                    dataType: .float16) * 2048)
        ]
        for descriptor in descriptors {
            #expect(throws: Never.self, "no backend for \(descriptor)") {
                try sut.backend(for: descriptor)
            }
        }
    }

    @Test func `a block described as a graph is one dispatch when a backend compiles it`() throws {
        // The seam the accelerator plugs into, asserted without it being
        // present: with no compiling backend registered every node falls back
        // to a primitive, which is thirteen dispatches for the block below. At
        // the measured 89-116 µs floor that is 1.5 ms per block, and 32 of them
        // would be 48 ms per token — which is why the compiled path exists.
        let sut = dispatcher()
        let shape = try TensorShape([64, 1])
        func value(_ name: String) -> GraphValue {
            GraphValue(name: name, shape: shape, dataType: .float16)
        }
        var nodes: [GraphNode] = []
        var previous = "x"
        for (index, operation) in [GraphOperation.rmsNorm, .matmul, .softmax, .matmul]
            .enumerated()
        {
            nodes.append(
                GraphNode(operation: operation, inputs: [previous], output: value("v\(index)")))
            previous = "v\(index)"
        }
        let graph = ComputeGraph(
            name: "block", inputs: [value("x")], outputs: [value(previous)], nodes: nodes)
        try graph.validate()

        let plan = sut.plan(graph)
        #expect(plan.regions.isEmpty)
        #expect(plan.dispatchCount == 4)
    }
}
