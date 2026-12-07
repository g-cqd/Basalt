import BasaltBackends
import BasaltCore
import BasaltFormats
import Testing

/// The residual streams `residualStreams` captures are the ones the forward pass computes.
@Suite("Residual stream capture")
struct ResidualStreamCaptureTests {
    private static func weights() throws -> ModelWeights {
        var fixture = HandBuiltModel(
            width: 16, heads: 2, keyValueHeads: 1, headDimension: 8, feedForward: 24, layers: 3)
        for layer in 0 ..< 3 { fixture.addBlock(layer, seed: UInt64(11 + layer)) }
        fixture.set(
            "token_embd.weight", shape: [16, 32], values: TensorFixtures.values(count: 512, seed: 81, scale: 0.6))
        fixture.set("output_norm.weight", shape: [16], values: Array(repeating: 1, count: 16))
        fixture.set("output.weight", shape: [16, 32], values: TensorFixtures.values(count: 512, seed: 82, scale: 0.5))
        return try fixture.build()
    }

    private static func cache(_ architecture: ArchitectureMetadata) throws -> InMemoryKeyValueCache {
        try InMemoryKeyValueCache(
            shape: KeyValueCacheShape(
                architecture: architecture, capacity: 16, storage: .none(.float32), budgetBytes: 1 << 24))
    }

    @Test func `the last block's stream, normalised and projected, is the model's logits`() throws {
        let weights = try Self.weights()
        let model = try LanguageModel(weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend()]))
        let tokens = [3, 17, 5, 29, 8]
        let streams = try model.residualStreams(tokens: tokens, cache: try Self.cache(weights.architecture))
        #expect(streams.count == 3)
        #expect(streams.allSatisfy { $0.count == tokens.count && $0.allSatisfy { $0.count == 16 } })
        // Different blocks write different streams.
        #expect(streams[0][4] != streams[2][4])

        let expected =
            try model.forward(
                tokens: tokens, positions: Array(0 ..< tokens.count), cache: try Self.cache(weights.architecture)
            )
            .toFloat32Array()
        // The final norm and the head, by hand, over the captured last stream.
        let gain = try weights.view(of: "output_norm.weight").materialisedFloat32()
        let head = try weights.view(of: "output.weight").materialisedFloat32()
        let epsilon = weights.architecture.normEpsilon
        for (position, row) in streams[2].enumerated() {
            let scale = 1 / (row.map { $0 * $0 }.reduce(0, +) / Float(row.count) + epsilon).squareRoot()
            let normalised = zip(row, gain).map { $0 * scale * $1 }
            for token in 0 ..< 32 {
                let logit = (0 ..< 16).reduce(Float(0)) { $0 + normalised[$1] * head[token * 16 + $1] }
                let reference = expected[position * 32 + token]
                #expect(abs(logit - reference) <= 1e-4 * max(1, abs(reference)), "position \(position) token \(token)")
            }
        }
    }

    @Test func `kept positions are the rows asked for, in order`() throws {
        let weights = try Self.weights()
        let model = try LanguageModel(weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend()]))
        let tokens = [3, 17, 5, 29, 8]
        let all = try model.residualStreams(tokens: tokens, cache: try Self.cache(weights.architecture))
        let kept = try model.residualStreams(
            tokens: tokens, cache: try Self.cache(weights.architecture), positions: [1, 4])
        #expect(kept.map(\.count) == [2, 2, 2])
        #expect(kept[1] == [all[1][1], all[1][4]])
        #expect(throws: EngineError.shapeMismatch(expected: [1], actual: [0])) {
            try model.residualStreams(tokens: [], cache: try Self.cache(weights.architecture))
        }
    }
}
