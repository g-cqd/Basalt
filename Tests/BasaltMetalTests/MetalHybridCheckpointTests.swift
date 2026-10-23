import BasaltBackends
import BasaltCore
import BasaltFormats
import Foundation
import Testing

@testable import BasaltMetal

/// The hybrid checkpoints on this machine, compiled, against the same checkpoints run one operation at a time.
///
/// The per-operation path is the host oracle: its linear-attention blocks run `GatedDeltaNet` on the host, which
/// `HybridModelTests` holds to an independent double-precision evaluation, and its text is what llama.cpp's is
/// (`bench.py verify`, which is the other half of this gate). What is asserted is greedy equality, token for token, at
/// prompt lengths either side of the convolution's history (three tokens for a four-tap filter) and across a
/// chunked prefill.
///
/// A fixture that is absent cancels its test with the path, never fails it.
@Suite("Compiled hybrid checkpoints", .serialized)
struct MetalHybridCheckpointTests {
    static let checkpoints = [
        "Qwen3.5-0.8B-Q8_0.gguf", "Qwen3.5-0.8B-Q4_0.gguf", "Qwen3.5-2B-Q4_K_M.gguf"
    ]

    /// The first forty token identifiers of `Benchmarks/Comparison/prompt-long.txt` in this family's vocabulary.
    static let prompt =
        "2064 369 6821 310 77058 449 1157 37652 5883 11 26410 290 440 1599 10462 314 1599 12461 11 440 19053 24288 383 279 74564 11 440 5090 39465 1274 14381 883 11 321 440 59815 68667 1472 279 38936"
        .split(separator: " ").compactMap { Int($0) }

    struct Scenario: CustomTestStringConvertible, Sendable {
        let promptLength: Int
        let chunk: Int
        /// The widths given a compiled region. A chunk of any other width runs through the per-operation path, so a
        /// prompt can alternate between the two and hand the recurrent state back and forth. Each region unpacks every
        /// weight to fp16 for itself, so a scenario compiles as few as it can.
        let compiled: [Int]
        var testDescription: String {
            "\(promptLength) tokens in chunks of \(chunk), compiled at \(compiled)"
        }
    }

    /// Two, three and four tokens are shorter than, equal to and just past what the convolution's history holds. Forty
    /// in chunks of sixteen is a prefill cut in three, with only the first two compiled and the last of eight on the
    /// host; forty in chunks of twenty is two compiled chunks; forty in one chunk is the whole prompt compiled.
    static let scenarios = [
        Scenario(promptLength: 2, chunk: 16, compiled: [2]),
        Scenario(promptLength: 3, chunk: 16, compiled: [3]),
        Scenario(promptLength: 4, chunk: 16, compiled: [4]),
        Scenario(promptLength: 5, chunk: 16, compiled: [5]),
        Scenario(promptLength: 40, chunk: 16, compiled: [16]),
        Scenario(promptLength: 40, chunk: 20, compiled: [20]),
        Scenario(promptLength: 40, chunk: 64, compiled: [40])
    ]

    private struct Pair {
        let oracle: LanguageModel
        let decoding: LanguageModel
        let shape: KeyValueCacheShape
        let backend: MetalBackend
    }

    private func load(_ name: String, at directory: URL = MetalFixtures.models) async throws -> Pair? {
        let url = directory.appendingPathComponent(name)
        try MetalFixtures.requireCheckpoint(url)
        guard let backend = MetalFixtures.backend() else { return nil }
        let weights = try ModelLoader(formats: [GGUFFormat.self, MLXFormat.self]).load(at: url)
        let dispatcher = BackendDispatcher(backends: [ReferenceBackend(), backend])
        let oracle = try LanguageModel(weights: weights, dispatcher: dispatcher)
        let shape = try KeyValueCacheShape(
            architecture: weights.architecture, capacity: 96, storage: .none(.float16),
            eviction: .refuse, budgetBytes: 1 << 30)
        let cache = try MetalKeyValueCache(shape: shape, on: backend)
        let decoding = await oracle.preparingDecode(over: cache, chaining: 8)
        guard decoding.model.compiledDecoder?.chainedSteps == 8 else {
            Issue.record("\(name): the decode step did not chain: \(decoding.declined ?? "no reason")")
            return nil
        }
        return Pair(oracle: oracle, decoding: decoding.model, shape: shape, backend: backend)
    }

    /// The decode-compiled model with this scenario's prefill regions, and no others.
    private func compiled(_ pair: Pair, for scenario: Scenario) async throws -> LanguageModel {
        let cache = try MetalKeyValueCache(shape: pair.shape, on: pair.backend)
        let prefilled = await pair.decoding.preparingPrefill(widths: scenario.compiled, over: cache)
        #expect(prefilled.declined.isEmpty, "\(scenario.testDescription): \(prefilled.declined)")
        return prefilled.model
    }

    private func generate(
        _ model: LanguageModel, _ pair: Pair, scenario: Scenario, batch: Int, tokens: Int,
        stop: Int? = nil
    ) async throws -> (tokens: [Int], state: [[UInt32]]) {
        let cache = try MetalKeyValueCache(shape: pair.shape, on: pair.backend)
        var options = GenerationOptions(maximumTokens: tokens, stopTokens: stop.map { [$0] } ?? [])
        options.decodeBatch = batch
        options.prefillChunk = scenario.chunk
        let stream = try model.stream(
            prompt: Array(Self.prompt.prefix(scenario.promptLength)), options: options, cache: cache)
        var produced: [Int] = []
        for try await token in stream { produced.append(token) }
        let store = try #require(cache.recurrentState)
        var state: [[UInt32]] = []
        for slot in 0 ..< store.shape.layerCount {
            store.withState(ofRecurrentLayer: slot) { convolution, delta in
                for tensor in [convolution, delta] {
                    state.append(
                        tensor.withSpan(of: Float.self) { span in
                            (0 ..< span.count).map { span[$0].bitPattern }
                        })
                }
            }
        }
        return (produced, state)
    }

    @Test(arguments: checkpoints)
    func `a compiled run continues as the per-operation path does`(_ name: String) async throws {
        guard let pair = try await load(name) else { return }
        for scenario in Self.scenarios {
            let model = try await compiled(pair, for: scenario)
            let expected = try await generate(
                pair.oracle, pair, scenario: scenario, batch: 1, tokens: 16)
            let chained = try await generate(model, pair, scenario: scenario, batch: 8, tokens: 16)
            let single = try await generate(model, pair, scenario: scenario, batch: 1, tokens: 16)
            #expect(expected.tokens.count == 16)
            #expect(chained.tokens == expected.tokens, "\(name), \(scenario.testDescription): chained")
            #expect(single.tokens == expected.tokens, "\(name), \(scenario.testDescription): unchained")
            // Chained and unchained steps are the same kernels over the same inputs, so their states are one.
            #expect(chained.state == single.state, "\(name), \(scenario.testDescription): state")
        }
    }

    @Test(arguments: checkpoints)
    func `a stop inside a batch on a real checkpoint leaves the unbatched run's state`(
        _ name: String
    ) async throws {
        guard let pair = try await load(name) else { return }
        let scenario = Scenario(promptLength: 5, chunk: 16, compiled: [5])
        let model = try await compiled(pair, for: scenario)
        let free = try await generate(model, pair, scenario: scenario, batch: 1, tokens: 24)
        for index in [1, 4, 8, 9, 15] where index < free.tokens.count {
            let stop = free.tokens[index]
            guard !free.tokens[..<index].contains(stop) else { continue }
            let one = try await generate(
                model, pair, scenario: scenario, batch: 1, tokens: 24, stop: stop)
            let eight = try await generate(
                model, pair, scenario: scenario, batch: 8, tokens: 24, stop: stop)
            #expect(one.tokens.count == index + 1)
            #expect(eight.tokens == one.tokens, "\(name), stop at \(index)")
            #expect(eight.state == one.state, "\(name), stop at \(index): the state differs")
        }
    }

    /// The 9B lives outside `/tmp`. Its weights unpacked to fp16 would be 18 GB, so its prompt chunks compile to the
    /// packed-weight GEMM (`PackedGEMM.metal`), which this is the end-to-end check of; the second scenario's last chunk
    /// (of 8) has no region and runs on the host, so the state changes hands. Two scenarios, since the per-operation
    /// oracle takes about a second a token at this size.
    @Test
    func `the 9B continues as the per-operation path does, its prefill packed`() async throws {
        let home = URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent(".models/llm")
        guard let pair = try await load("Ornith-1.5-9B-Q4_K_M.gguf", at: home) else { return }
        for scenario in [
            Scenario(promptLength: 5, chunk: 16, compiled: [5]),
            Scenario(promptLength: 40, chunk: 16, compiled: [16])
        ] {
            let model = try await compiled(pair, for: scenario)
            let expected = try await generate(
                pair.oracle, pair, scenario: scenario, batch: 1, tokens: 10)
            let chained = try await generate(model, pair, scenario: scenario, batch: 8, tokens: 10)
            #expect(chained.tokens == expected.tokens, "\(scenario.testDescription)")
        }
    }
}
