import BasaltBackends
import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltMetal

/// Differential verification and interleaved A/B benchmark for `delta_rule_chunked`
/// (Yang, Kautz & Hatamizadeh, ICLR 2025, §3.2) against `HybridReference.delta` and `delta_rule`.
@Suite("Chunkwise WY Gated DeltaNet")
struct MetalChunkedDeltaTests {
    static let tolerance: Float = 1e-5

    struct ShapeCase: CustomTestStringConvertible, Sendable {
        let shape: HybridReference.Delta
        let tokens: Int
        var testDescription: String {
            "\(shape.keyHeads)/\(shape.valueHeads) heads, \(shape.keyDimension)x\(shape.valueDimension), "
                + "\(shape.grouped ? "grouped" : "tiled"), \(tokens) tokens"
        }
    }

    static let cases = [
        ShapeCase(
            shape: .init(keyHeads: 2, valueHeads: 4, keyDimension: 8, valueDimension: 5, grouped: false),
            tokens: 1),
        ShapeCase(
            shape: .init(keyHeads: 2, valueHeads: 4, keyDimension: 8, valueDimension: 5, grouped: true),
            tokens: 31),
        ShapeCase(
            shape: .init(keyHeads: 2, valueHeads: 4, keyDimension: 16, valueDimension: 35, grouped: false),
            tokens: 32),
        ShapeCase(
            shape: .init(keyHeads: 4, valueHeads: 8, keyDimension: 128, valueDimension: 128, grouped: true),
            tokens: 33),
        ShapeCase(
            shape: .init(keyHeads: 16, valueHeads: 16, keyDimension: 128, valueDimension: 128, grouped: false),
            tokens: 64),
        ShapeCase(
            shape: .init(keyHeads: 16, valueHeads: 32, keyDimension: 128, valueDimension: 128, grouped: true),
            tokens: 97),
        ShapeCase(
            shape: .init(keyHeads: 2, valueHeads: 4, keyDimension: 64, valueDimension: 48, grouped: false),
            tokens: 512)
    ]

    private struct Inputs {
        var qk: [Float]
        var conv: [Float]
        var beta: [Float]
        var alpha: [Float]
        var timeStepBias: [Float]
        var decayRate: [Float]
        var state: [Float]
        let convStride: Int
        let tokens: Int
    }

    private func makeInputs(_ shape: HybridReference.Delta, tokens: Int, seed: UInt64) -> Inputs {
        let keyWidth = shape.keyHeads * shape.keyDimension
        let valueWidth = shape.valueHeads * shape.valueDimension
        let stride = 2 * keyWidth + valueWidth
        let conv = GraphFixtures.values(count: tokens * stride, seed: seed, scale: 2)
        let qk = HybridReference.l2Normalise(
            input: conv, inputStride: stride, heads: 2 * shape.keyHeads, keyHeads: shape.keyHeads,
            dimension: shape.keyDimension, tokens: tokens, epsilon: 1e-6,
            queryScale: 1 / Float(shape.keyDimension).squareRoot())
        return Inputs(
            qk: qk, conv: conv,
            beta: GraphFixtures.values(count: tokens * shape.valueHeads, seed: seed &+ 1, scale: 3),
            alpha: GraphFixtures.values(count: tokens * shape.valueHeads, seed: seed &+ 2, scale: 3),
            timeStepBias: GraphFixtures.values(count: shape.valueHeads, seed: seed &+ 3, scale: 1),
            decayRate: GraphFixtures.values(count: shape.valueHeads, seed: seed &+ 4, scale: 1)
                .map { -abs($0) - 0.01 },
            state: GraphFixtures.values(
                count: shape.valueHeads * shape.valueDimension * shape.keyDimension, seed: seed &+ 5,
                scale: 0.5),
            convStride: stride, tokens: tokens)
    }

    private func compare(
        _ shape: HybridReference.Delta, _ inputs: Inputs, harness: HybridKernelHarness
    ) throws -> (output: Float, state: Float) {
        var expectedState = inputs.state
        let expected = HybridReference.delta(
            shape, qk: inputs.qk, conv: inputs.conv, convStride: inputs.convStride,
            beta: inputs.beta, alpha: inputs.alpha, timeStepBias: inputs.timeStepBias,
            decayRate: inputs.decayRate, state: &expectedState, tokens: inputs.tokens)
        let offset = 7
        let sentinelTail = [Float](repeating: -13, count: 5)
        let plane = [Float](repeating: -11, count: offset) + inputs.state + sentinelTail
        let state = harness.buffer(plane)
        let output = harness.buffer([Float](repeating: .nan, count: expected.count))
        let rowsPerGroup = DeltaParams.chunkedRowsPerThreadgroup
        try harness.run(
            .deltaRuleChunked,
            threadgroups: MTLSize(
                width: (shape.valueDimension + rowsPerGroup - 1) / rowsPerGroup,
                height: shape.valueHeads, depth: 1),
            buffers: [
                harness.buffer(inputs.qk), harness.buffer(inputs.conv), harness.buffer(inputs.beta),
                harness.buffer(inputs.alpha), harness.buffer(inputs.timeStepBias),
                harness.buffer(inputs.decayRate), state, output
            ],
            parameters: DeltaParams(
                keyHeadCount: UInt32(shape.keyHeads), valueHeadCount: UInt32(shape.valueHeads),
                keyHeadDimension: UInt32(shape.keyDimension),
                valueHeadDimension: UInt32(shape.valueDimension), tokens: UInt32(inputs.tokens),
                grouped: shape.grouped ? 1 : 0, stateOffset: UInt32(offset),
                valueStride: UInt32(inputs.convStride)))
        let produced = harness.floats(output, count: expected.count)
        let fullPlane = harness.floats(state, count: plane.count)
        let after = Array(fullPlane[offset ..< (offset + inputs.state.count)])
        #expect(Array(fullPlane[..<offset]) == [Float](repeating: -11, count: offset))
        #expect(Array(fullPlane[(offset + inputs.state.count)...]) == sentinelTail)
        return (
            HybridKernelHarness.worstRelativeError(produced, expected),
            HybridKernelHarness.worstRelativeError(after, expectedState)
        )
    }

    @Test(arguments: cases)
    func `chunked WY delta rule matches the scalar reference across chunk boundaries`(
        _ test: ShapeCase
    ) throws {
        guard let harness = HybridKernelHarness() else { return }
        let inputs = makeInputs(test.shape, tokens: test.tokens, seed: 200)
        let worst = try compare(test.shape, inputs, harness: harness)
        #expect(worst.output < Self.tolerance, "output error \(worst.output)")
        #expect(worst.state < Self.tolerance, "state error \(worst.state)")
    }

    @Test
    func `chunked WY delta rule handles extreme decay underflow and zero write strength`() throws {
        guard let harness = HybridKernelHarness() else { return }
        let shape = HybridReference.Delta(
            keyHeads: 2, valueHeads: 4, keyDimension: 128, valueDimension: 36, grouped: true)

        var underflow = makeInputs(shape, tokens: 45, seed: 301)
        underflow.alpha = underflow.alpha.map { _ in 30 }
        underflow.decayRate = underflow.decayRate.map { _ in -50 }
        let worstUnderflow = try compare(shape, underflow, harness: harness)
        #expect(worstUnderflow.output.isFinite && worstUnderflow.output < Self.tolerance)
        #expect(worstUnderflow.state.isFinite && worstUnderflow.state < Self.tolerance)

        var zeroBeta = makeInputs(shape, tokens: 40, seed: 302)
        zeroBeta.beta = zeroBeta.beta.map { _ in -1e4 }
        let worstZeroBeta = try compare(shape, zeroBeta, harness: harness)
        #expect(worstZeroBeta.output < Self.tolerance)
        #expect(worstZeroBeta.state < Self.tolerance)
    }

    @Test
    func `compiled hybrid prefill dispatches deltaRuleChunked above threshold and matches host oracle`()
        async throws
    {
        guard let backend = MetalFixtures.backend() else { return }
        let fixture = try GraphFixtures.hybrid(.wide(order: .grouped), seed: 19)
        let weights = try fixture.build()
        let hostModel = try LanguageModel(
            weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend()]))
        let gpuBase = try LanguageModel(
            weights: weights,
            dispatcher: BackendDispatcher(backends: [ReferenceBackend(), backend]))
        let shape = try KeyValueCacheShape(
            architecture: fixture.architecture, capacity: 256, storage: .none(.float32),
            eviction: .refuse, budgetBytes: 1 << 26)
        let hostCache = try InMemoryKeyValueCache(shape: shape)
        let gpuCache = try MetalKeyValueCache(shape: shape, on: backend)

        let prepared = await MetalKernel.$chunkedDeltaMinimumTokens.withValue(32) {
            await gpuBase.preparingPrefill(widths: [65], over: gpuCache)
        }
        #expect(prepared.declined.isEmpty)

        let prompt = (0 ..< 65).map { ($0 * 7 + 3) % fixture.architecture.vocabularySize }
        let positions = Array(0 ..< 65)
        let expected = try hostModel.logitsOfLastPosition(
            tokens: prompt, positions: positions, cache: hostCache)
        let produced = try prepared.model.logitsOfLastPosition(
            tokens: prompt, positions: positions, cache: gpuCache)
        let err = HybridKernelHarness.worstRelativeError(produced, expected)
        #expect(err < 2e-5, "compiled hybrid prefill logit error \(err)")
    }

    @Test(.measurementOnly)
    func `interleaved A-B race on Qwen3.5 16-head and 32-head 128x128 shapes`() throws {
        guard let harness = HybridKernelHarness() else { return }
        func f3(_ x: Double) -> String { "\((x * 1000).rounded() / 1000)" }
        func f2(_ x: Double) -> String { "\((x * 100).rounded() / 100)" }
        for (label, kh, vh, grouped) in [("0.8B_16h", 16, 16, false), ("9B_16k32v", 16, 32, true)] {
            for tokens in [32, 64, 128, 256, 512] {
                let shape = HybridReference.Delta(
                    keyHeads: kh, valueHeads: vh, keyDimension: 128, valueDimension: 128,
                    grouped: grouped)
                let inputs = makeInputs(shape, tokens: tokens, seed: 404)
                let qkBuf = harness.buffer(inputs.qk)
                let convBuf = harness.buffer(inputs.conv)
                let betaBuf = harness.buffer(inputs.beta)
                let alphaBuf = harness.buffer(inputs.alpha)
                let biasBuf = harness.buffer(inputs.timeStepBias)
                let rateBuf = harness.buffer(inputs.decayRate)
                let stateA = harness.buffer(inputs.state)
                let stateB = harness.buffer(inputs.state)
                let outA = harness.buffer([Float](repeating: 0, count: tokens * vh * 128))
                let outB = harness.buffer([Float](repeating: 0, count: tokens * vh * 128))
                let params = DeltaParams(
                    keyHeadCount: UInt32(kh), valueHeadCount: UInt32(vh), keyHeadDimension: 128,
                    valueHeadDimension: 128, tokens: UInt32(tokens), grouped: grouped ? 1 : 0,
                    stateOffset: 0, valueStride: UInt32(inputs.convStride))
                let gridSeq = MTLSize(
                    width: 128 / DeltaParams.rowsPerThreadgroup, height: vh, depth: 1)
                let gridChunk = MTLSize(
                    width: 128.dividedRoundingUp(by: DeltaParams.chunkedRowsPerThreadgroup),
                    height: vh, depth: 1)
                var seqTimes: [Double] = []
                var chunkTimes: [Double] = []
                for round in 0 ..< 14 {
                    if round % 2 == 0 {
                        let tSeq = try harness.run(
                            .deltaRule, threadgroups: gridSeq,
                            buffers: [qkBuf, convBuf, betaBuf, alphaBuf, biasBuf, rateBuf, stateA, outA],
                            parameters: params)
                        let tChunk = try harness.run(
                            .deltaRuleChunked, threadgroups: gridChunk,
                            buffers: [qkBuf, convBuf, betaBuf, alphaBuf, biasBuf, rateBuf, stateB, outB],
                            parameters: params)
                        if round >= 2 {
                            seqTimes.append(tSeq * 1e3)
                            chunkTimes.append(tChunk * 1e3)
                        }
                    } else {
                        let tChunk = try harness.run(
                            .deltaRuleChunked, threadgroups: gridChunk,
                            buffers: [qkBuf, convBuf, betaBuf, alphaBuf, biasBuf, rateBuf, stateB, outB],
                            parameters: params)
                        let tSeq = try harness.run(
                            .deltaRule, threadgroups: gridSeq,
                            buffers: [qkBuf, convBuf, betaBuf, alphaBuf, biasBuf, rateBuf, stateA, outA],
                            parameters: params)
                        if round >= 2 {
                            seqTimes.append(tSeq * 1e3)
                            chunkTimes.append(tChunk * 1e3)
                        }
                    }
                }
                seqTimes.sort()
                chunkTimes.sort()
                let medSeq = seqTimes[seqTimes.count / 2]
                let medChunk = chunkTimes[chunkTimes.count / 2]
                print(
                    "DELTA_AB[\(label) T=\(tokens)]: seq=\(f3(medSeq)) ms [min=\(f3(seqTimes[0]))], "
                        + "chunked=\(f3(medChunk)) ms [min=\(f3(chunkTimes[0]))], speedup=\(f2(medSeq / medChunk))x")
            }
        }
    }
}
