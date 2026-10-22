import BasaltCore
import Foundation
import Testing

@testable import BasaltBackends

/// A hybrid model, the whole of it, against an evaluation that shares no code with the engine.
///
/// This is the specification the GPU path is held to: whatever a kernel does, the host path's answer is the
/// answer, and this suite is what says the host path's answer is the model's.
@Suite("Hybrid model")
struct HybridModelTests {
    private typealias Fixture = HybridModelFixture

    private static let tokens = [3, 17, 5, 29, 11, 2, 23]

    private func engine(
        _ fixture: Fixture
    ) throws -> (model: LanguageModel, cache: InMemoryKeyValueCache) {
        let weights = try fixture.model.build()
        let (dispatcher, _) = BackendDispatcher.discovering([ReferenceBackend.self])
        let model = try LanguageModel(weights: weights, dispatcher: dispatcher)
        let cache = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: weights.architecture, capacity: 16, storage: .none(.float32),
                budgetBytes: 1 << 24))
        return (model, cache)
    }

    /// Logits for every position, feeding the tokens in the given chunk sizes.
    private func logits(
        _ fixture: Fixture, chunks: [Int], tokens: [Int] = tokens
    ) throws -> (logits: [[Float]], cache: InMemoryKeyValueCache) {
        let (model, cache) = try engine(fixture)
        var rows: [[Float]] = []
        var position = 0
        for size in chunks {
            let slice = Array(tokens[position ..< position + size])
            let output =
                try model.forward(
                    tokens: slice, positions: Array(position ..< position + size), cache: cache
                )
                .toFloat32Array()
            for row in 0 ..< size {
                rows.append(Array(output[row * Fixture.vocabulary ..< (row + 1) * Fixture.vocabulary]))
            }
            position += size
        }
        return (rows, cache)
    }

    private func reference(_ fixture: Fixture, tokens: [Int] = tokens) -> [[Double]] {
        var evaluator = HybridReference(fixture)
        return tokens.enumerated().map { evaluator.step(token: $0.element, position: $0.offset) }
    }

    private func worstDisagreement(_ engine: [[Float]], _ expected: [[Double]]) -> Double {
        var worst = 0.0
        for (row, expectedRow) in zip(engine, expected) {
            for (value, truth) in zip(row, expectedRow) {
                worst = Swift.max(worst, abs(Double(value) - truth) / (1 + abs(truth)))
            }
        }
        return worst
    }

    // MARK: - Against the independent evaluation

    @Test(arguments: [ValueHeadOrder.tiled, .grouped], [[7], [1, 1, 1, 1, 1, 1, 1], [3, 4], [5, 1, 1]])
    func `every chunking of the prompt reproduces the independent evaluation`(
        order: ValueHeadOrder, chunks: [Int]
    ) throws {
        let fixture = try Fixture(order: order)
        let produced = try logits(fixture, chunks: chunks).logits
        let disagreement = worstDisagreement(produced, reference(fixture))
        #expect(disagreement < 2e-4, "worst relative disagreement \(disagreement) over \(chunks)")
    }

    @Test func `the two value-head orders are different models`() throws {
        let tiled = try logits(try Fixture(order: .tiled), chunks: [7]).logits
        let grouped = try logits(try Fixture(order: .grouped), chunks: [7]).logits
        let gap = zip(tiled, grouped).flatMap { zip($0, $1) }.map { abs($0 - $1) }.max() ?? 0
        // The same weights read with the other head mapping: if this were noise-sized, a loader that picked
        // the wrong order would pass every other test here.
        #expect(gap > 1e-2, "tiled and grouped agree to \(gap)")
    }

    @Test func `a chunking does not change the logits at all, only the arithmetic order of projections`() throws {
        let fixture = try Fixture(order: .tiled)
        let whole = try logits(fixture, chunks: [7]).logits
        let single = try logits(fixture, chunks: [1, 1, 1, 1, 1, 1, 1]).logits
        let gap = zip(whole, single).flatMap { zip($0, $1) }.map { abs($0 - $1) }.max() ?? 0
        #expect(gap < 1e-5, "whole against token-by-token differ by \(gap)")
    }

    // MARK: - State

    @Test func `the cache counts the tokens the recurrent state has absorbed`() throws {
        let (_, cache) = try logits(try Fixture(order: .tiled), chunks: [3, 4])
        let state = try #require(cache.recurrentState)
        #expect(state.consumedTokenCount == 7)
        // One attention block, so one cache slot, holding every position.
        #expect(cache.shape.layerCount == 1)
        #expect(cache.length(ofLayer: 0) == 7)
        #expect(state.shape.layerCount == 3)
    }

    @Test func `a state cannot be cut back to an earlier token, though the keys could`() throws {
        let (_, cache) = try logits(try Fixture(order: .tiled), chunks: [7])
        #expect(throws: EngineError.self) { try cache.truncate(toLength: 5) }
        // Refused as a whole: the keys were not shortened either, or the halves would describe two contexts.
        #expect(cache.length(ofLayer: 0) == 7)
        try cache.truncate(toLength: 7)
    }

    @Test func `a reset returns the whole cache to the state before the first token`() throws {
        let fixture = try Fixture(order: .grouped)
        let (model, cache) = try engine(fixture)
        let positions = Array(0 ..< Self.tokens.count)
        let first = try model.forward(tokens: Self.tokens, positions: positions, cache: cache)
            .toFloat32Array()
        cache.reset()
        #expect(cache.recurrentState?.consumedTokenCount == 0)
        let second = try model.forward(tokens: Self.tokens, positions: positions, cache: cache)
            .toFloat32Array()
        #expect(first == second, "a reset cache did not reproduce a fresh one")
    }

    @Test func `the state a block carries is not shared between two caches`() throws {
        let fixture = try Fixture(order: .tiled)
        let (model, left) = try engine(fixture)
        let (_, right) = try engine(fixture)
        _ = try model.forward(tokens: [1, 2, 3], positions: [0, 1, 2], cache: left)
        #expect(left.recurrentState?.consumedTokenCount == 3)
        #expect(right.recurrentState?.consumedTokenCount == 0)
    }

    // MARK: - Refusals the hybrid path must keep

    @Test func `a cache built without the hybrid's state is refused rather than run stateless`() throws {
        let fixture = try Fixture(order: .tiled)
        let weights = try fixture.model.build()
        let (dispatcher, _) = BackendDispatcher.discovering([ReferenceBackend.self])
        let model = try LanguageModel(weights: weights, dispatcher: dispatcher)
        let stateless = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                layerCount: 1, keyValueHeadCount: Fixture.keyValueHeads,
                headDimension: Fixture.headDimension, capacity: 16, storage: .none(.float32),
                budgetBytes: 1 << 24))
        #expect(throws: EngineError.self) {
            try model.forward(tokens: [1], positions: [0], cache: stateless)
        }
    }

    @Test func `a compiled region lowers a hybrid model, each block as the kind it is`() throws {
        let fixture = try Fixture(order: .tiled)
        let weights = try fixture.model.build()
        let support = try ArchitectureSupport(of: weights)
        let graph = try DecodeGraph.lower(
            of: weights, support: support, layerCount: 4, outputNorm: "output_norm.weight",
            head: "output.weight")
        func nodes(_ operation: GraphOperation) -> [GraphNode] {
            graph.nodes.filter { $0.operation == operation }
        }
        // Three delta-net blocks: a convolution, a normalisation and a recurrence each, on slots 0, 1 and 2.
        #expect(nodes(.convolution).compactMap(\.attributes.recurrentSlot) == [0, 1, 2])
        #expect(nodes(.deltaRule).compactMap(\.attributes.recurrentSlot) == [0, 1, 2])
        #expect(nodes(.l2Norm).count == 3)
        // One gated attention block, on the first and only key/value slot: its query projection split in two,
        // both rotations turning part of the head, and its output gated.
        #expect(nodes(.querySplit).compactMap(\.attributes.part) == [0, 1])
        #expect(nodes(.attention).compactMap(\.attributes.layerIndex) == [0])
        #expect(nodes(.rope).compactMap(\.attributes.rotaryDimension) == [4, 4])
        #expect(nodes(.sigmoid).count == 1)
    }

    @Test func `speculative decoding over a recurrent state is refused`() throws {
        let fixture = try Fixture(order: .tiled)
        let (model, _) = try engine(fixture)
        #expect(throws: EngineError.self) {
            try SpeculativeDecoder(
                draft: model, target: model,
                draftLength: DraftLengthPolicy(
                    targetFixedCost: 1, targetMarginalCost: 0.1, draftCost: 0.2))
        }
    }
}
