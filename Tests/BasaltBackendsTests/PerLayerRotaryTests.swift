import BasaltCore
import Foundation
import Testing

@testable import BasaltBackends

/// Two blocks of the same checkpoint, turning by different angles.
///
/// Gemma 3 and Gemma 4 give their local blocks a rotary base of 10 000 and their
/// global blocks 1 000 000 — a hundredfold difference in how quickly the slowest
/// components of a head turn, which is the difference between a block that
/// treats a hundred tokens as far apart and a block that treats ten thousand
/// that way. That is what those blocks were trained for, and it is invisible
/// afterwards: a rotation is orthogonal whatever its base, so every head keeps
/// unit norm, every activation stays finite, and a model run entirely at the
/// global base writes fluent English with the wrong sense of distance in five
/// sixths of its blocks.
///
/// So the question here is not whether the header was read — `LayerRotaryFrequencyTests`
/// asks that — but whether the *block* turned by what the header said. It is
/// asked of the key/value cache, which holds the key projection after the
/// rotation and before anything else touches it.
@Suite("Per-layer rotation")
struct PerLayerRotaryTests {
    private let headDimension = 4
    private let heads = 2
    private let width = 8

    private func dispatcher() -> BackendDispatcher {
        let (sut, _) = BackendDispatcher.discovering([ReferenceBackend.self])
        return sut
    }

    /// Two blocks holding the same weights, so that the only thing that can
    /// differ between them is the rotation.
    private func model() -> HandBuiltModel {
        var sut = HandBuiltModel(
            width: width, heads: heads, keyValueHeads: heads, headDimension: headDimension,
            feedForward: width, layers: 2, ropeTheta: 1_000_000, architecture: "gemma3")
        sut.addBlock(0, seed: 801)
        for tensor in sut.tensors where tensor.name.hasPrefix("blk.0.") {
            sut.set(
                tensor.name.replacingOccurrences(of: "blk.0.", with: "blk.1."),
                shape: tensor.shape, values: tensor.values)
        }
        return sut
    }

    /// One head's cached key after block `layer` ran `hidden` at `position`.
    private func cachedKey(
        _ weights: ModelWeights, layer: Int, head: Int, hidden: [Float], position: Int
    ) throws -> [Float] {
        let store = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: weights.architecture, capacity: 1, storage: .none(.float32),
                budgetBytes: 1 << 20))
        _ = try TransformerLayer(layer: layer, of: weights, dispatcher: dispatcher())
            .forward(
                hidden: try TensorFixtures.float32(hidden, shape: [width, 1]),
                positions: [position], cache: store)
        var destination = MutableTensor(
            dataType: .float32, shape: try TensorShape([headDimension, 1]))
        try store.read(.keys, layer: layer, head: head, into: &destination)
        return try destination.toFloat32Array()
    }

    @Test func `a local block turns by the local base and a global block by the global one`()
        throws
    {
        // Both blocks hold identical weights and see identical input, so at
        // position zero — where the rotation is the identity — their cached keys
        // must be the same vector. At any other position they must not be, and
        // each must be that same vector turned by *its own* base.
        let sut = model()
        let weights = try sut.build(metadata: [
            ("gemma3.rope.freq_base_swa", .float(10_000)),
            ("gemma3.attention.sliding_window_pattern", .integer(2))
        ])
        let support = try ArchitectureSupport(of: weights)
        #expect(support.rotary.isLocal(0), "block 0 should be the local one")
        #expect(!support.rotary.isLocal(1), "block 1 should attend over everything")

        let hidden = TensorFixtures.values(count: width, seed: 81, scale: 0.7)
        let position = 3
        for head in 0 ..< heads {
            let raw = try cachedKey(weights, layer: 0, head: head, hidden: hidden, position: 0)
            #expect(
                try cachedKey(weights, layer: 1, head: head, hidden: hidden, position: 0) == raw,
                "head \(head): the two blocks are not the same projection")

            let local = try cachedKey(
                weights, layer: 0, head: head, hidden: hidden, position: position)
            let global = try cachedKey(
                weights, layer: 1, head: head, hidden: hidden, position: position)
            let expectedLocal = try rotatedHead(
                raw, position: position, headDimension: headDimension, theta: 10_000)
            let expectedGlobal = try rotatedHead(
                raw, position: position, headDimension: headDimension, theta: 1_000_000)

            for element in 0 ..< headDimension {
                #expect(
                    Tolerance.agree(local[element], expectedLocal[element], relative: 1e-5),
                    "head \(head) element \(element): local block turned to \(local[element])")
                #expect(
                    Tolerance.agree(global[element], expectedGlobal[element], relative: 1e-5),
                    "head \(head) element \(element): global block turned to \(global[element])")
            }
            // And the two answers are not the same answer, which is what makes
            // the agreements above evidence rather than arithmetic about one
            // table used twice.
            #expect(
                zip(local, global).contains { !Tolerance.agree($0, $1, relative: 1e-3) },
                "head \(head): both blocks turned by the same base")
        }
    }

    @Test func `a checkpoint with one base turns every block by it`() throws {
        // The other half, and the one that would be silent: a second base
        // invented for a model that states none would turn half the stack by a
        // series nobody asked for.
        let sut = model()
        let weights = try sut.build()
        #expect(try ArchitectureSupport(of: weights).rotary.variesByLayer == false)

        let hidden = TensorFixtures.values(count: width, seed: 82, scale: 0.7)
        for head in 0 ..< heads {
            let first = try cachedKey(weights, layer: 0, head: head, hidden: hidden, position: 5)
            let second = try cachedKey(weights, layer: 1, head: head, hidden: hidden, position: 5)
            #expect(first == second, "head \(head): two blocks of one base disagreed")
        }
    }

    @Test func `the local base reaches a block through the whole model, not just a lone one`()
        throws
    {
        // A block built on its own resolves its own `ArchitectureSupport`; a
        // block built by `LanguageModel` is handed the model's. The second path
        // is the one every real generation takes, and a per-layer table dropped
        // on the way through it would be invisible in the test above.
        var sut = model()
        sut.set(
            "token_embd.weight", shape: [width, 32],
            values: TensorFixtures.values(count: width * 32, seed: 83, scale: 0.5))
        sut.set("output_norm.weight", shape: [width], values: [Float](repeating: 1, count: width))
        sut.set(
            "output.weight", shape: [width, 32],
            values: TensorFixtures.values(count: width * 32, seed: 84, scale: 0.5))
        let split = try sut.build(metadata: [
            ("gemma3.rope.freq_base_swa", .float(10_000)),
            ("gemma3.attention.sliding_window_pattern", .integer(2))
        ])
        let single = try sut.build()

        func logits(_ weights: ModelWeights) throws -> [Float] {
            let model = try LanguageModel(weights: weights, dispatcher: dispatcher())
            let cache = try InMemoryKeyValueCache(
                shape: try KeyValueCacheShape(
                    architecture: weights.architecture, capacity: 4, budgetBytes: 1 << 20))
            return try model.logitsOfLastPosition(
                tokens: [1, 2, 3], positions: [0, 1, 2], cache: cache)
        }

        let two = try logits(split)
        let one = try logits(single)
        #expect(two.count == 32)
        #expect(two.allSatisfy { $0.isFinite })
        #expect(
            zip(two, one).contains { !Tolerance.agree($0, $1, relative: 1e-5) },
            "the second base changed nothing once the model was assembled")
    }
}
