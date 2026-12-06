import BasaltBackends
import Foundation
import Testing

@testable import BasaltCore
@testable import BasaltMetal

/// A whole model's decode step with the SwiGLU fold and without it, through `LanguageModel` as generation runs it.
///
/// ``MetalSwiGLUProjectionTests`` holds each twin to the three launches it replaces on one feed-forward. This holds the
/// fold to the thing it is for: every logit of every step, bit for bit, through residuals, a cache that fills, and two
/// blocks whose second reads what the first's fused launch wrote.
@Suite("A whole decode step under the SwiGLU fold", .serialized)
struct MetalSwiGLUDecodeTests {
    struct Arm {
        let model: LanguageModel
        let cache: MetalKeyValueCache
        let compiled: MetalCompiledGraph
    }

    /// A model prepared for decode with the fold `fused` or not, over a cache of its own.
    static func arm(
        _ weights: ModelWeights, backend: MetalBackend, fused: Bool, capacity: Int, chaining: Int = 1
    ) async throws -> Arm {
        let model = try LanguageModel(
            weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend(), backend]))
        let shape = try KeyValueCacheShape(
            architecture: weights.architecture, capacity: capacity, storage: .none(.float16),
            eviction: .refuse, budgetBytes: 1 << 30)
        let cache = try MetalKeyValueCache(shape: shape, on: backend)
        let (prepared, declined) = await MetalGraphFusion.$fusesSwiGLUProjection.withValue(fused) {
            await model.preparingDecode(over: cache, chaining: chaining)
        }
        #expect(declined == nil, "decode was declined: \(declined ?? "")")
        let compiled = try #require(prepared.compiledDecoder?.compiled as? MetalCompiledGraph)
        return Arm(model: prepared, cache: cache, compiled: compiled)
    }

    @Test(arguments: [TensorDataType.float32, .float16])
    func `every logit of every step is unchanged by the fold`(storage: TensorDataType) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        var fixture = GraphFixtures(
            width: 64, heads: 4, keyValueHeads: 2, headDimension: 16, feedForward: 96, layers: 2)
        fixture.fill()
        let weights = try fixture.build(storage: storage)
        let fused = try await Self.arm(weights, backend: backend, fused: true, capacity: 32)
        let apart = try await Self.arm(weights, backend: backend, fused: false, capacity: 32)
        // Two launches a block, two blocks: the arms really are different plans.
        #expect(apart.compiled.stepCount == fused.compiled.stepCount + 2 * 2)

        var token = 1
        for position in 0 ..< 12 {
            let got = try fused.model.logitsOfLastPosition(
                tokens: [token], positions: [position], cache: fused.cache)
            let expected = try apart.model.logitsOfLastPosition(
                tokens: [token], positions: [position], cache: apart.cache)
            #expect(got.count == expected.count)
            let differing = zip(got, expected).filter { $0.bitPattern != $1.bitPattern }.count
            #expect(differing == 0, "\(storage) position \(position): \(differing) logits differ")
            token = SamplingPolicy.argmax(expected)
        }
    }

    /// Decode steps a second for each arm, raced round by round in one process.
    ///
    /// Measurement only: consecutive runs of this machine differ by more than the effect, so the arms alternate within
    /// one run, the order flipping every round, and the figure is the best round of each. Weights are fp16 at a 0.6B
    /// model's widths over eight blocks with a 24-token head, so it prices the blocks and not the vocabulary. Raced twice:
    /// one step a submission, as `logitsOfLastPosition` runs it, and eight chained on device, as a token stream runs it.
    @Test(.measurementOnly, arguments: [1, 8])
    func `decode steps a second with the fold and without it`(chaining: Int) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        var fixture = GraphFixtures(
            width: 1024, heads: 16, keyValueHeads: 8, headDimension: 64, feedForward: 3072, layers: 8)
        fixture.fill()
        let weights = try fixture.build(storage: .float16)
        let arms = [
            try await Self.arm(weights, backend: backend, fused: true, capacity: 1024, chaining: chaining),
            try await Self.arm(weights, backend: backend, fused: false, capacity: 1024, chaining: chaining)
        ]
        var best = [Double.infinity, .infinity]
        let steps = 48
        for round in 0 ..< 8 {
            for index in round.isMultiple(of: 2) ? [0, 1] : [1, 0] {
                let seconds = try Self.time(arms[index], steps: steps, from: round * steps, chaining: chaining)
                best[index] = Swift.min(best[index], seconds)
            }
        }
        for (index, name) in ["SwiGLU fold", "unfused"].enumerated() {
            let compiled = arms[index].compiled
            print(
                "[swiglu] chaining \(chaining) \(name): \(compiled.stepCount) launches in "
                    + "\(compiled.barrierCount + 1) groups, best \(Int((best[index] * 1e6).rounded())) µs a step "
                    + "(\(Int((1 / best[index]).rounded())) steps/s)")
        }
        print("[swiglu] chaining \(chaining) fused / unfused = \(Int((best[0] / best[1] * 1000).rounded()))/1000")
    }

    /// Seconds a decode step over `steps` steps from `position`, one a submission or `chaining` chained on device.
    private static func time(_ arm: Arm, steps: Int, from position: Int, chaining: Int) throws -> Double {
        let clock = ContinuousClock()
        let start = clock.now
        if chaining == 1 {
            for step in 0 ..< steps {
                _ = try arm.model.logitsOfLastPosition(
                    tokens: [step % 24], positions: [position + step], cache: arm.cache)
            }
        } else {
            let decoder = try #require(arm.model.compiledDecoder)
            var token = 1
            for chunk in stride(from: 0, to: steps, by: chaining) {
                let produced = try decoder.chained(
                    firstToken: token, firstPosition: position + chunk, steps: chaining, forbidding: [],
                    cache: arm.cache)
                token = produced.last ?? token
            }
        }
        return (clock.now - start) / .seconds(1) / Double(steps)
    }
}
