import BasaltBackends
import BasaltCore
import Foundation
import Testing

@testable import BasaltMetal

/// A whole hybrid model compiled into regions, against the same model run one operation at a time through
/// ``ReferenceBackend``: the host path, which `HybridModelTests` holds to an independent double-precision
/// evaluation.
///
/// What is asserted is the invariant `MetalDecodeGraphTests` states: token identity at every step, and a relative
/// bound on the logits tight enough that a dropped term could not hide in it. A missed decay, a gate applied to
/// the wrong half of the query projection or a state carried across the wrong chunk boundary moves a logit by
/// percent.
@Suite("Compiled hybrid model")
struct MetalHybridDecodeTests {
    private struct Setup {
        let reference: LanguageModel
        let compiled: LanguageModel
        let hostCache: InMemoryKeyValueCache
        let deviceCache: MetalKeyValueCache
        let vocabulary: Int
    }

    private func setup(
        backend: MetalBackend, shape: GraphFixtures.HybridShape, prefillWidth: Int,
        capacity: Int = 32
    ) async throws -> Setup? {
        let fixture = try GraphFixtures.hybrid(shape)
        let weights = try fixture.build()
        let oracle = BackendDispatcher(backends: [ReferenceBackend()])
        let mixed = BackendDispatcher(backends: [ReferenceBackend(), backend])
        let cacheShape = try KeyValueCacheShape(
            architecture: fixture.architecture, capacity: capacity, storage: .none(.float32),
            budgetBytes: 1 << 26)
        let deviceCache = try MetalKeyValueCache(shape: cacheShape, on: backend)
        let model = try LanguageModel(weights: weights, dispatcher: mixed)
        let prepared = await model.preparingDecode(over: deviceCache)
        guard prepared.model.compiledDecoder != nil else {
            Issue.record("the decode step did not compile: \(prepared.declined ?? "no reason")")
            return nil
        }
        let batched = await prepared.model.preparingPrefill(
            widths: [prefillWidth], over: deviceCache)
        guard batched.declined.isEmpty else {
            Issue.record("the prompt chunk did not compile: \(batched.declined)")
            return nil
        }
        return Setup(
            reference: try LanguageModel(weights: weights, dispatcher: oracle),
            compiled: batched.model,
            hostCache: try InMemoryKeyValueCache(shape: cacheShape),
            deviceCache: deviceCache, vocabulary: fixture.architecture.vocabularySize)
    }

    private func compare(
        _ setup: Setup, prefill: Int, decode: Int, tolerance: Float
    ) throws -> Float {
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        let prompt = (0 ..< prefill)
            .map { _ -> Int in
                state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                return Int(state >> 40) % setup.vocabulary
            }
        let expectedPrefill = try setup.reference.logitsOfLastPosition(
            tokens: prompt, positions: Array(0 ..< prefill), cache: setup.hostCache)
        let producedPrefill = try setup.compiled.logitsOfLastPosition(
            tokens: prompt, positions: Array(0 ..< prefill), cache: setup.deviceCache)

        var worst: Float = 0
        func account(_ expected: [Float], _ produced: [Float], step: String) {
            for index in expected.indices {
                let scale = Swift.max(abs(expected[index]), 1)
                worst = Swift.max(worst, abs(expected[index] - produced[index]) / scale)
            }
            #expect(
                SamplingPolicy.argmax(expected) == SamplingPolicy.argmax(produced),
                "\(step): the compiled region chose a different token")
        }
        account(expectedPrefill, producedPrefill, step: "prefill")
        var tokens = [SamplingPolicy.argmax(expectedPrefill)]
        for step in 1 ..< Swift.max(decode, 2) {
            let position = prefill + step - 1
            let expected = try setup.reference.logitsOfLastPosition(
                tokens: [tokens[step - 1]], positions: [position], cache: setup.hostCache)
            let produced = try setup.compiled.logitsOfLastPosition(
                tokens: [tokens[step - 1]], positions: [position], cache: setup.deviceCache)
            account(expected, produced, step: "decode[\(step)]")
            tokens.append(SamplingPolicy.argmax(expected))
        }
        #expect(worst <= tolerance, "worst relative logit difference \(worst)")
        return worst
    }

    @Test(arguments: [ValueHeadOrder.tiled, .grouped])
    func `a compiled miniature chooses the oracle's tokens, prefill and decode`(
        order: ValueHeadOrder
    ) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        var shape = GraphFixtures.HybridShape()
        shape.order = order
        guard let setup = try await setup(backend: backend, shape: shape, prefillWidth: 7)
        else { return }
        let worst = try compare(setup, prefill: 7, decode: 9, tolerance: 2e-3)
        print("HYBRID tiny \(order.rawValue): worst \(worst)")
    }

    @Test(arguments: [ValueHeadOrder.tiled, .grouped])
    func `a miniature with working-size key heads agrees too`(order: ValueHeadOrder) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        guard
            let setup = try await setup(
                backend: backend, shape: .wide(order: order), prefillWidth: 6)
        else { return }
        let worst = try compare(setup, prefill: 6, decode: 8, tolerance: 2e-3)
        print("HYBRID wide \(order.rawValue): worst \(worst)")
    }
}
