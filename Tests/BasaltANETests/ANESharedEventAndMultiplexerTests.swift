import BasaltANE
import BasaltBackends
import BasaltCore
import BasaltFormats
import Foundation
import Metal
import Testing

@Suite("ANE hardware shared events & CPU+GPU+ANE multiplexer")
struct ANESharedEventAndMultiplexerTests {
    @Test func `GPU -> ANE -> GPU hardware MTLSharedEvent pipeline enforces order with zero CPU copy`()
        async throws
    {
        guard let ane = try? NumericalGate.backend(),
            let dev = MTLCreateSystemDefaultDevice(),
            let pair = ANESharedEventPair(device: dev),
            let q1 = dev.makeCommandQueue(),
            let q2 = dev.makeCommandQueue()
        else { return }

        // Sequence = 32 -> 64 bytes/row (dense ANE row stride!), identity * 2 on [64, 32]
        let channels = 64
        let sequence = 32
        let elemCount = channels * sequence
        var w = MutableTensor(dataType: .float16, shape: try TensorShape([channels, channels]))
        w.withMutableSpan(of: Float16.self) { dst in
            for i in 0 ..< channels { dst[i * channels + i] = 2.0 }
        }
        let graph = try GraphFixtures.singleNode(
            .matmul, inputs: ["x", "w"], constants: ["w": try w.view(named: "w")],
            channels: channels, sequence: sequence, outputChannels: channels)

        let compiled = try #require(try await ane.compile(graph) as? ANECompiledGraph)
        let inZeroCopy = try #require(compiled.makeZeroCopyMetalBuffer(forInput: "x", device: dev))
        let outZeroCopy = try #require(compiled.makeZeroCopyMetalBuffer(forOutput: "y", device: dev))

        let elemBytes = elemCount * 2
        guard let srcBuf = dev.makeBuffer(length: elemBytes, options: .storageModeShared),
            let dstBuf = dev.makeBuffer(length: elemBytes, options: .storageModeShared)
        else { return }
        let srcPtr = unsafe srcBuf.contents().bindMemory(to: Float16.self, capacity: elemCount)
        for i in 0 ..< elemCount { unsafe srcPtr[i] = Float16(Float(i % 7) - 3.0) }
        unsafe memset(inZeroCopy.buffer.contents(), 0, elemBytes)
        unsafe memset(outZeroCopy.buffer.contents(), 0, elemBytes)
        unsafe memset(dstBuf.contents(), 0, elemBytes)

        // Submit ANE FIRST (blocks in firmware waiting on pair.waitEvent == 1)
        try compiled.submitWithSharedEvents(pair, waitValue: 1, signalValue: 1)

        // Enqueue GPU consumer on q2 waiting for pair.signalEvent == 1
        let cb2 = try #require(q2.makeCommandBuffer())
        cb2.encodeWaitForEvent(pair.signalEvent, value: 1)
        let bl2 = try #require(cb2.makeBlitCommandEncoder())
        bl2.copy(
            from: outZeroCopy.buffer, sourceOffset: 0, to: dstBuf, destinationOffset: 0,
            size: elemBytes)
        bl2.endEncoding()
        cb2.commit()

        // GPU producer on q1 writes input into ANE's zero-copy IOSurface and signals waitEvent = 1!
        let cb1 = try #require(q1.makeCommandBuffer())
        let bl1 = try #require(cb1.makeBlitCommandEncoder())
        bl1.copy(
            from: srcBuf, sourceOffset: 0, to: inZeroCopy.buffer, destinationOffset: 0,
            size: elemBytes)
        bl1.endEncoding()
        cb1.encodeSignalEvent(pair.waitEvent, value: 1)
        cb1.commit()

        #expect(pair.waitCompletion(timeoutMilliseconds: 1000))
        await cb2.completed()

        // Verify hardware pipeline computed y = 2 * x accurately with zero CPU copies!
        let dstPtr = unsafe dstBuf.contents().bindMemory(to: Float16.self, capacity: elemCount)
        for i in 0 ..< 16 {
            let expected = Float(Float16(Float(i % 7) - 3.0)) * 2.0
            let actual = Float(unsafe dstPtr[i])
            #expect(abs(actual - expected) < 0.05)
        }
    }

    @Test func `MultiplexedComputeBackend splits columns across ANE + CPU lanes and matches oracle`()
        throws
    {
        guard let ane = try? NumericalGate.backend() else { return }
        let aneLane = ANEMatrixLane(ane: ane)
        let cpuLane = ReferenceBackend()
        let mux = try MultiplexedComputeBackend(
            lanes: [
                .init(backend: aneLane, weightShare: 0.7, columnAlignment: 64),
                .init(backend: cpuLane, weightShare: 0.3, columnAlignment: 16)
            ],
            minimumWorkThreshold: 1)

        let rows = 32
        let inner = 64
        let cols = 192
        var x = MutableTensor(dataType: .float16, shape: try TensorShape([inner, rows]))
        var w = MutableTensor(dataType: .float16, shape: try TensorShape([inner, cols]))
        x.withMutableSpan(of: Float16.self) { dst in
            for i in 0 ..< dst.count { dst[i] = Float16(Float((i * 13) % 19 - 9) * 0.05) }
        }
        w.withMutableSpan(of: Float16.self) { dst in
            for i in 0 ..< dst.count { dst[i] = Float16(Float((i * 7) % 17 - 8) * 0.05) }
        }

        let req = try MatrixMultiplyRequest(
            input: try x.view(named: "x"), weights: try w.view(named: "w"))
        var muxOut = MutableTensor(dataType: .float32, shape: req.outputShape)
        var refOut = MutableTensor(dataType: .float32, shape: req.outputShape)
        try mux.matrixMultiply(req, into: &muxOut)
        try cpuLane.matrixMultiply(req, into: &refOut)

        let m = try muxOut.toFloat32Array()
        let r = try refOut.toFloat32Array()
        var maxErr: Float = 0
        for i in 0 ..< m.count { maxErr = Swift.max(maxErr, abs(m[i] - r[i])) }
        #expect(maxErr < 0.02, "Multiplexed ANE+CPU output diverged from oracle: maxErr=\(maxErr)")
    }

    @Test
    func
        `Live multi-layer heterogeneous prefill (ANE FFN + ANESharedEventPair + Reference/GPU attention) matches oracle on SmolLM2`()
        async throws
    {
        let path = "/tmp/basalt-models/SmolLM2-135M-Instruct-f16.gguf"
        guard FileManager.default.fileExists(atPath: path),
            let ane = try? NumericalGate.backend(),
            let dev = MTLCreateSystemDefaultDevice()
        else { return }

        let weights = try GGUFFormat.load(at: URL(fileURLWithPath: path))
        let ref = ReferenceBackend()
        let dispatcher = BackendDispatcher(backends: [ref])
        let depth = 4
        let promptTokens = [1, 49151, 9690, 198, 2683, 359, 253, 5356]
        let positions = Array(0 ..< promptTokens.count)

        // Oracle: pure single-device 4-layer LanguageModel prefill.
        let oracleModel = try LanguageModel(
            weights: weights, dispatcher: dispatcher, layerCount: depth)
        let cacheShape = try KeyValueCacheShape(
            layerCount: depth,
            keyValueHeadCount: weights.architecture.keyValueHeadCount,
            headDimension: weights.architecture.headDimension,
            capacity: 64,
            budgetBytes: 64 << 20)
        let oracleCache = try InMemoryKeyValueCache(shape: cacheShape)
        let oracleLogits = try oracleModel.logitsOfLastPosition(
            tokens: promptTokens, positions: positions, cache: oracleCache)

        // Heterogeneous: compile layers 0..<4 FFN onto ANE with ANESharedEventPair zero-copy hardware bridge!
        let offload = try await ANEMultiLayerPrefillOffload.compile(
            weights: weights, layerRange: 0 ..< depth, tokens: promptTokens.count,
            ane: ane, device: dev)
        var heteroModel = try LanguageModel(
            weights: weights, dispatcher: dispatcher, layerCount: depth)
        heteroModel.prefillOffloads[promptTokens.count] = offload
        let heteroCache = try InMemoryKeyValueCache(shape: cacheShape)
        let heteroLogits = try heteroModel.logitsOfLastPosition(
            tokens: promptTokens, positions: positions, cache: heteroCache)

        #expect(heteroLogits.count == oracleLogits.count)
        let oracleTop = Self.argmax(oracleLogits)
        let heteroTop = Self.argmax(heteroLogits)
        #expect(
            heteroTop == oracleTop,
            "Heterogeneous ANE-FFN prefill top-1 token \(heteroTop) != oracle \(oracleTop)")
        var maxDiff: Float = 0
        for i in 0 ..< oracleLogits.count {
            maxDiff = Swift.max(maxDiff, abs(oracleLogits[i] - heteroLogits[i]))
        }
        #expect(
            maxDiff < 0.25,
            "Heterogeneous 4-layer ANE-FFN + SharedEvent prefill diverged from FP32 oracle: maxDiff=\(maxDiff)")
    }

    @Test func `Live multi-layer MultiplexedComputeBackend (ANE + CPU) prefill matches oracle on SmolLM2`()
        throws
    {
        let path = "/tmp/basalt-models/SmolLM2-135M-Instruct-f16.gguf"
        guard FileManager.default.fileExists(atPath: path),
            let ane = try? NumericalGate.backend()
        else { return }

        let weights = try GGUFFormat.load(at: URL(fileURLWithPath: path))
        let ref = ReferenceBackend()
        let aneLane = ANEMatrixLane(ane: ane)
        let mux = try MultiplexedComputeBackend(
            lanes: [
                .init(backend: aneLane, weightShare: 0.7, columnAlignment: 64),
                .init(backend: ref, weightShare: 0.3, columnAlignment: 16)
            ],
            minimumWorkThreshold: 8 * 576 * 576)

        let depth = 2
        let promptTokens = [1, 9690, 198, 2683, 359, 253, 5356, 17]
        let positions = Array(0 ..< promptTokens.count)
        let cacheShape = try KeyValueCacheShape(
            layerCount: depth,
            keyValueHeadCount: weights.architecture.keyValueHeadCount,
            headDimension: weights.architecture.headDimension,
            capacity: 64,
            budgetBytes: 64 << 20)

        let oracleModel = try LanguageModel(
            weights: weights, dispatcher: BackendDispatcher(backends: [ref]), layerCount: depth)
        let oracleLogits = try oracleModel.logitsOfLastPosition(
            tokens: promptTokens, positions: positions,
            cache: try InMemoryKeyValueCache(shape: cacheShape))

        let muxModel = try LanguageModel(
            weights: weights, dispatcher: BackendDispatcher(backends: [mux, ref]),
            layerCount: depth)
        let muxLogits = try muxModel.logitsOfLastPosition(
            tokens: promptTokens, positions: positions,
            cache: try InMemoryKeyValueCache(shape: cacheShape))

        #expect(Self.argmax(muxLogits) == Self.argmax(oracleLogits))
        var maxDiff: Float = 0
        for i in 0 ..< oracleLogits.count {
            maxDiff = Swift.max(maxDiff, abs(oracleLogits[i] - muxLogits[i]))
        }
        #expect(maxDiff < 0.25, "Multiplexed ANE+CPU prefill diverged from oracle: maxDiff=\(maxDiff)")
    }

    private static func argmax(_ values: [Float]) -> Int {
        var bestIdx = 0
        var bestVal = -Float.infinity
        for (i, v) in values.enumerated() where v > bestVal {
            bestVal = v
            bestIdx = i
        }
        return bestIdx
    }
}
